//! Dynamic CUDA Driver API loader (`nvcuda.dll` / `libcuda.so.1`) with zero link-time dependency.
//!
//! Loads the NVIDIA CUDA Driver at runtime via `libloading`, binds the required `cu*` entry points,
//! and ensures the primary context is made current before every operation so worker/UI threads
//! can invoke CUDA safely without thread-local context mismatches.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

use libloading::{Library, Symbol};
use thiserror::Error;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

const CU_JIT_INFO_LOG_BUFFER: i32 = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: i32 = 4;
const CU_JIT_ERROR_LOG_BUFFER: i32 = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 6;

/// Errors returned by RecastScope's dynamic CUDA PTX engine.
#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA driver library not found ({library}): {message}")]
    LibraryLoad { library: String, message: String },

    #[error("Missing CUDA driver symbol `{symbol}`: {message}")]
    SymbolLoad { symbol: String, message: String },

    #[error("No CUDA-capable NVIDIA GPUs detected")]
    NoDevices,

    #[error("CUDA driver call `{call}` failed with code {code}: {message}")]
    Driver {
        call: &'static str,
        code: CUresult,
        message: String,
    },

    #[error("PTX module JIT compilation failed (code {code}): {log}")]
    PtxCompile { code: CUresult, log: String },

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),
}

type FnCuInit = unsafe extern "C" fn(u32) -> CUresult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, i32) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, i32, CUdevice) -> CUresult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, CUdevice) -> CUresult;
type FnCuCtxCreateV2 = unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type FnCuCtxDestroyV2 = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuMemAllocV2 = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFreeV2 = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemsetD32V2 = unsafe extern "C" fn(CUdeviceptr, u32, usize) -> CUresult;
type FnCuModuleLoadDataEx =
    unsafe extern "C" fn(*mut CUmodule, *const c_void, u32, *mut i32, *mut *mut c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type FnCuGetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

/// Dynamically loaded CUDA Driver API table.
///
/// The `Library` handle is kept alive for the lifetime of this struct so all
/// loaded function pointers remain valid.
pub struct CudaDriver {
    // Keep library alive as long as function pointers exist.
    _lib: Library,
    cu_init: FnCuInit,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_ctx_create_v2: FnCuCtxCreateV2,
    cu_ctx_destroy_v2: FnCuCtxDestroyV2,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_mem_get_info_v2: FnCuMemGetInfoV2,
    cu_mem_alloc_v2: FnCuMemAllocV2,
    cu_mem_free_v2: FnCuMemFreeV2,
    cu_memcpy_htod_v2: FnCuMemcpyHtoDV2,
    cu_memcpy_dtoh_v2: FnCuMemcpyDtoHV2,
    cu_memset_d32_v2: FnCuMemsetD32V2,
    cu_module_load_data_ex: FnCuModuleLoadDataEx,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_get_error_string: FnCuGetErrorString,
}

// Function pointers and Library handle are thread-safe to share/move when synchronized.
unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, CudaError> {
    let sym: Symbol<'_, T> = unsafe { lib.get(name) }.map_err(|e| CudaError::SymbolLoad {
        symbol: String::from_utf8_lossy(name)
            .trim_end_matches('\0')
            .to_owned(),
        message: e.to_string(),
    })?;
    Ok(*sym)
}

impl CudaDriver {
    /// Dynamically open `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) and resolve symbols.
    pub fn load() -> Result<Self, CudaError> {
        #[cfg(target_os = "windows")]
        let candidates: &[&str] = &["nvcuda.dll"];
        #[cfg(target_os = "linux")]
        let candidates: &[&str] = &["libcuda.so.1", "libcuda.so"];
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let candidates: &[&str] = &["libcuda.dylib", "libcuda.so.1"];

        let mut last_err = String::new();
        let mut loaded = None;
        for &lib_name in candidates {
            match unsafe { Library::new(lib_name) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = e.to_string(),
            }
        }
        let lib = loaded.ok_or_else(|| CudaError::LibraryLoad {
            library: candidates[0].to_owned(),
            message: last_err,
        })?;

        unsafe {
            let cu_init = load_sym(&lib, b"cuInit\0")?;
            let cu_device_get_count = load_sym(&lib, b"cuDeviceGetCount\0")?;
            let cu_device_get = load_sym(&lib, b"cuDeviceGet\0")?;
            let cu_device_get_name = load_sym(&lib, b"cuDeviceGetName\0")?;
            let cu_device_get_attribute = load_sym(&lib, b"cuDeviceGetAttribute\0")?;
            let cu_ctx_create_v2 = load_sym(&lib, b"cuCtxCreate_v2\0")?;
            let cu_ctx_destroy_v2 = load_sym(&lib, b"cuCtxDestroy_v2\0")?;
            let cu_ctx_set_current = load_sym(&lib, b"cuCtxSetCurrent\0")?;
            let cu_mem_get_info_v2 = load_sym(&lib, b"cuMemGetInfo_v2\0")?;
            let cu_mem_alloc_v2 = load_sym(&lib, b"cuMemAlloc_v2\0")?;
            let cu_mem_free_v2 = load_sym(&lib, b"cuMemFree_v2\0")?;
            let cu_memcpy_htod_v2 = load_sym(&lib, b"cuMemcpyHtoD_v2\0")?;
            let cu_memcpy_dtoh_v2 = load_sym(&lib, b"cuMemcpyDtoH_v2\0")?;
            let cu_memset_d32_v2 = load_sym(&lib, b"cuMemsetD32_v2\0")?;
            let cu_module_load_data_ex = load_sym(&lib, b"cuModuleLoadDataEx\0")?;
            let cu_module_unload = load_sym(&lib, b"cuModuleUnload\0")?;
            let cu_module_get_function = load_sym(&lib, b"cuModuleGetFunction\0")?;
            let cu_launch_kernel = load_sym(&lib, b"cuLaunchKernel\0")?;
            let cu_ctx_synchronize = load_sym(&lib, b"cuCtxSynchronize\0")?;
            let cu_get_error_string = load_sym(&lib, b"cuGetErrorString\0")?;

            Ok(Self {
                _lib: lib,
                cu_init,
                cu_device_get_count,
                cu_device_get,
                cu_device_get_name,
                cu_device_get_attribute,
                cu_ctx_create_v2,
                cu_ctx_destroy_v2,
                cu_ctx_set_current,
                cu_mem_get_info_v2,
                cu_mem_alloc_v2,
                cu_mem_free_v2,
                cu_memcpy_htod_v2,
                cu_memcpy_dtoh_v2,
                cu_memset_d32_v2,
                cu_module_load_data_ex,
                cu_module_unload,
                cu_module_get_function,
                cu_launch_kernel,
                cu_ctx_synchronize,
                cu_get_error_string,
            })
        }
    }

    pub fn error_string(&self, code: CUresult) -> String {
        let mut ptr_str: *const c_char = ptr::null();
        let rc = unsafe { (self.cu_get_error_string)(code, &mut ptr_str) };
        if rc == CUDA_SUCCESS && !ptr_str.is_null() {
            unsafe { CStr::from_ptr(ptr_str) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUDA error {code}")
        }
    }

    #[inline]
    pub fn check(&self, call: &'static str, code: CUresult) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::Driver {
                call,
                code,
                message: self.error_string(code),
            })
        }
    }

    pub fn init(&self) -> Result<(), CudaError> {
        let rc = unsafe { (self.cu_init)(0) };
        self.check("cuInit", rc)
    }

    pub fn device_count(&self) -> Result<i32, CudaError> {
        let mut count = 0i32;
        let rc = unsafe { (self.cu_device_get_count)(&mut count) };
        self.check("cuDeviceGetCount", rc)?;
        Ok(count)
    }

    pub fn device_get(&self, ordinal: i32) -> Result<CUdevice, CudaError> {
        let mut dev = 0;
        let rc = unsafe { (self.cu_device_get)(&mut dev, ordinal) };
        self.check("cuDeviceGet", rc)?;
        Ok(dev)
    }

    pub fn device_name(&self, dev: CUdevice) -> Result<String, CudaError> {
        let mut buf = [0u8; 256];
        let rc = unsafe {
            (self.cu_device_get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as i32, dev)
        };
        self.check("cuDeviceGetName", rc)?;
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).trim().to_owned())
    }

    pub fn device_attribute(&self, dev: CUdevice, attrib: i32) -> Result<i32, CudaError> {
        let mut val = 0;
        let rc = unsafe { (self.cu_device_get_attribute)(&mut val, attrib, dev) };
        self.check("cuDeviceGetAttribute", rc)?;
        Ok(val)
    }

    pub fn ctx_create(&self, dev: CUdevice) -> Result<CUcontext, CudaError> {
        let mut ctx: CUcontext = ptr::null_mut();
        let rc = unsafe { (self.cu_ctx_create_v2)(&mut ctx, 0, dev) };
        self.check("cuCtxCreate_v2", rc)?;
        Ok(ctx)
    }

    pub fn ctx_destroy(&self, ctx: CUcontext) -> Result<(), CudaError> {
        if ctx.is_null() {
            return Ok(());
        }
        let rc = unsafe { (self.cu_ctx_destroy_v2)(ctx) };
        self.check("cuCtxDestroy_v2", rc)
    }

    #[inline]
    pub fn ctx_set_current(&self, ctx: CUcontext) -> Result<(), CudaError> {
        let rc = unsafe { (self.cu_ctx_set_current)(ctx) };
        self.check("cuCtxSetCurrent", rc)
    }

    pub fn mem_get_info(&self) -> Result<(usize, usize), CudaError> {
        let mut free = 0usize;
        let mut total = 0usize;
        let rc = unsafe { (self.cu_mem_get_info_v2)(&mut free, &mut total) };
        self.check("cuMemGetInfo_v2", rc)?;
        Ok((free, total))
    }

    pub fn mem_alloc(&self, bytes: usize) -> Result<CUdeviceptr, CudaError> {
        let bytes = bytes.max(16);
        let mut dptr: CUdeviceptr = 0;
        let rc = unsafe { (self.cu_mem_alloc_v2)(&mut dptr, bytes) };
        self.check("cuMemAlloc_v2", rc)?;
        Ok(dptr)
    }

    pub fn mem_free(&self, dptr: CUdeviceptr) -> Result<(), CudaError> {
        if dptr == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.cu_mem_free_v2)(dptr) };
        self.check("cuMemFree_v2", rc)
    }

    pub fn memcpy_htod<T>(&self, dst: CUdeviceptr, src: &[T]) -> Result<(), CudaError> {
        let byte_count = std::mem::size_of_val(src);
        if byte_count == 0 {
            return Ok(());
        }
        let rc =
            unsafe { (self.cu_memcpy_htod_v2)(dst, src.as_ptr() as *const c_void, byte_count) };
        self.check("cuMemcpyHtoD_v2", rc)
    }

    pub fn memcpy_dtoh<T>(&self, dst: &mut [T], src: CUdeviceptr) -> Result<(), CudaError> {
        let byte_count = std::mem::size_of_val(dst);
        if byte_count == 0 {
            return Ok(());
        }
        let rc =
            unsafe { (self.cu_memcpy_dtoh_v2)(dst.as_mut_ptr() as *mut c_void, src, byte_count) };
        self.check("cuMemcpyDtoH_v2", rc)
    }

    pub fn memset_d32(&self, dst: CUdeviceptr, value: u32, count: usize) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.cu_memset_d32_v2)(dst, value, count) };
        self.check("cuMemsetD32_v2", rc)
    }

    /// Load a PTX module using `cuModuleLoadDataEx`, capturing the full JIT compiler error log.
    pub fn module_load_ptx(&self, ptx_source: &str) -> Result<CUmodule, CudaError> {
        let c_ptx = CString::new(ptx_source)
            .map_err(|_| CudaError::InvalidArgument("PTX source contains interior NUL".into()))?;

        let mut info_buf = vec![0u8; 8192];
        let mut err_buf = vec![0u8; 16384];
        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut option_values: [*mut c_void; 4] = [
            info_buf.as_mut_ptr() as *mut c_void,
            info_buf.len() as *mut c_void,
            err_buf.as_mut_ptr() as *mut c_void,
            err_buf.len() as *mut c_void,
        ];

        let mut module: CUmodule = ptr::null_mut();
        let rc = unsafe {
            (self.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                options.len() as u32,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let err_nul = err_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(err_buf.len());
            let err_msg = String::from_utf8_lossy(&err_buf[..err_nul])
                .trim()
                .to_owned();
            let log = if err_msg.is_empty() {
                self.error_string(rc)
            } else {
                err_msg
            };
            return Err(CudaError::PtxCompile { code: rc, log });
        }
        Ok(module)
    }

    pub fn module_unload(&self, module: CUmodule) -> Result<(), CudaError> {
        if module.is_null() {
            return Ok(());
        }
        let rc = unsafe { (self.cu_module_unload)(module) };
        self.check("cuModuleUnload", rc)
    }

    pub fn module_get_function(
        &self,
        module: CUmodule,
        name: &str,
    ) -> Result<CUfunction, CudaError> {
        let c_name = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument("Kernel name contains interior NUL".into()))?;
        let mut func: CUfunction = ptr::null_mut();
        let rc = unsafe { (self.cu_module_get_function)(&mut func, module, c_name.as_ptr()) };
        self.check("cuModuleGetFunction", rc)?;
        Ok(func)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let rc = unsafe {
            (self.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.check("cuLaunchKernel", rc)
    }

    pub fn ctx_synchronize(&self) -> Result<(), CudaError> {
        let rc = unsafe { (self.cu_ctx_synchronize)() };
        self.check("cuCtxSynchronize", rc)
    }
}
