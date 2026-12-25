//! Thin, zero-overhead wrapper around objc2-metal (Metal 4.0) for compute workloads.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

pub fn wait_ok(cb: &CmdBuf, ctx: &str) {
    cb.waitUntilCompleted();
    let st = cb.status();
    if st != MTLCommandBufferStatus::Completed {
        let err = cb
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| format!("status={st:?}"));
        panic!("Metal command buffer failed ({ctx}): {err}");
    }
}

struct SendRset(Retained<ProtocolObject<dyn MTLResidencySet>>);
unsafe impl Send for SendRset {}
unsafe impl Sync for SendRset {}

struct ResidencyKeepAlive {
    rset: Arc<SendRset>,
    stop: Arc<AtomicBool>,
    ticks: Arc<AtomicU32>,
    handle: Option<JoinHandle<()>>,
}

pub struct Gpu {
    pub dev: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    psos: std::cell::RefCell<HashMap<String, Pso>>,
    residency: std::cell::RefCell<Option<ResidencyKeepAlive>>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some(mut ka) = self.residency.borrow_mut().take() {
            ka.stop.store(true, Ordering::Relaxed);
            if let Some(h) = ka.handle.take() {
                let _ = h.join();
            }
            self.queue.removeResidencySet(&ka.rset.0);
            ka.rset.0.endResidency();
        }
    }
}

impl Gpu {
    pub fn new(src: &str, kernels: &[&str]) -> Gpu {
        let dev = MTLCreateSystemDefaultDevice().expect("no Metal device");
        let queue = dev.newCommandQueue().expect("queue");
        Self::from_dev_queue(dev, queue, src, kernels)
    }

    pub fn with_shared_queue(parent: &Gpu, src: &str, kernels: &[&str]) -> Gpu {
        Self::from_dev_queue(parent.dev.clone(), parent.queue.clone(), src, kernels)
    }

    fn from_dev_queue(
        dev: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        src: &str,
        kernels: &[&str],
    ) -> Gpu {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Fast);
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .unwrap_or_else(|e| panic!("Metal compile failed:\n{}", e.localizedDescription()));
        let g = Gpu { dev, queue, lib, psos: Default::default(), residency: Default::default() };
        for k in kernels {
            g.pso(k);
        }
        g
    }

    pub fn pso(&self, name: &str) -> Pso {
        if let Some(p) = self.psos.borrow().get(name) {
            return p.clone();
        }
        let f = self.lib.newFunctionWithName(&NSString::from_str(name))
            .unwrap_or_else(|| panic!("kernel {name} missing"));
        let p = self.dev.newComputePipelineStateWithFunction_error(&f)
            .unwrap_or_else(|e| panic!("pso {name}: {}", e.localizedDescription()));
        assert_eq!(p.threadExecutionWidth(), 32, "kernel {name} requires SIMD width 32");
        assert!(p.maxTotalThreadsPerThreadgroup() >= 256, "kernel {name} requires max TG >= 256");
        self.psos.borrow_mut().insert(name.to_string(), p.clone());
        p
    }

    pub fn buffer(&self, len: usize) -> Buf {
        self.dev.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .expect("alloc buffer")
    }

    pub fn buffer_with(&self, data: &[u8]) -> Buf {
        let b = self.buffer(data.len());
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.contents().as_ptr() as *mut u8, data.len()); }
        b
    }

    pub fn buffer_nocopy(&self, ptr: *mut u8, len: usize) -> Buf {
        unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new(ptr as *mut c_void).unwrap(),
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
                .expect("no-copy buffer (needs page-aligned ptr/len)")
        }
    }

    pub fn cmd(&self) -> CmdBuf {
        if let Some(ka) = self.residency.borrow().as_ref() {
            ka.ticks.store(36_000, Ordering::Relaxed); // keep alive 180s (36000 * 5ms)
        }
        self.queue.commandBufferWithUnretainedReferences().expect("cmdbuf")
    }

    /// Pin ONLY fixed resident buffers (weights + fixed recurrent/scratch buffers — NEVER lazy 1M KV!)
    /// into an MTLResidencySet with a 5ms `requestResidency()` keep-alive heartbeat (matching llama.cpp
    /// `ggml-metal-device.m:1010-1025`) so macOS IOGPU never unwires weights during 1s+ tool gaps!
    pub fn set_resident(&self, bufs: &[&Buf]) {
        let desc = MTLResidencySetDescriptor::new();
        unsafe { desc.setInitialCapacity(bufs.len()); }
        let rset = self
            .dev
            .newResidencySetWithDescriptor_error(&desc)
            .unwrap_or_else(|e| panic!("MTLResidencySet failed: {}", e.localizedDescription()));
        for b in bufs {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&***b);
            rset.addAllocation(alloc);
        }
        rset.commit();
        rset.requestResidency();
        self.queue.addResidencySet(&rset);

        let rset_arc = Arc::new(SendRset(rset));
        let stop = Arc::new(AtomicBool::new(false));
        let ticks = Arc::new(AtomicU32::new(36_000));
        let r_bg = Arc::clone(&rset_arc);
        let s_bg = Arc::clone(&stop);
        let t_bg = Arc::clone(&ticks);
        let handle = std::thread::spawn(move || {
            while !s_bg.load(Ordering::Relaxed) {
                let rem = t_bg.load(Ordering::Relaxed);
                if rem > 0 {
                    r_bg.0.requestResidency();
                    t_bg.store(rem - 1, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });

        let mut slot = self.residency.borrow_mut();
        if let Some(mut old) = slot.replace(ResidencyKeepAlive { rset: rset_arc, stop, ticks, handle: Some(handle) }) {
            old.stop.store(true, Ordering::Relaxed);
            if let Some(h) = old.handle.take() {
                let _ = h.join();
            }
            self.queue.removeResidencySet(&old.rset.0);
            old.rset.0.endResidency();
        }
    }

    pub fn blit_copies(&self, copies: &[(&Buf, usize, &Buf, usize, usize)], ctx: &str) {
        let cb = self.cmd();
        let bl = cb.blitCommandEncoder().expect("blit encoder");
        for &(src, soff, dst, doff, size) in copies {
            if size > 0 {
                unsafe {
                    bl.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, soff, dst, doff, size);
                }
            }
        }
        bl.endEncoding();
        cb.commit();
        wait_ok(&cb, ctx);
    }
}

pub struct Enc {
    pub e: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl Enc {
    pub fn new(cb: &CmdBuf) -> Enc {
        Enc { e: cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).expect("encoder") }
    }
    #[inline] pub fn pso(&self, p: &Pso) { self.e.setComputePipelineState(p); }
    #[inline] pub fn buf(&self, b: &Buf, off: usize, idx: usize) { unsafe { self.e.setBuffer_offset_atIndex(Some(b), off, idx); } }
    #[inline] pub fn bytes<T>(&self, v: &T, idx: usize) {
        unsafe { self.e.setBytes_length_atIndex(NonNull::new(v as *const T as *mut c_void).unwrap(), std::mem::size_of::<T>(), idx); }
    }
    #[inline] pub fn dispatch(&self, grid: (usize, usize, usize), tg: usize) {
        self.e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid.0, height: grid.1, depth: grid.2 },
            MTLSize { width: tg, height: 1, depth: 1 },
        );
    }
    #[inline] pub fn dispatch_2d(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        self.e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid.0, height: grid.1, depth: grid.2 },
            MTLSize { width: tg.0, height: tg.1, depth: tg.2 },
        );
    }
    #[inline] pub fn barrier(&self) { self.e.memoryBarrierWithScope(MTLBarrierScope::Buffers); }
    pub fn end(self) { self.e.endEncoding(); }
}
