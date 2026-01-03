use std::mem::MaybeUninit;

use cubecl_core::server::Binding;
use cudarc::nccl::sys::{ncclComm_t, ncclDataType_t, ncclUniqueId, ncclRedOp_t, ncclScalarResidence_t};
use cubecl_runtime::ext::{ClientExtention, ExtType, ExtensionError};

#[derive(Debug)]
pub struct NcclComm(*mut cudarc::nccl::sys::ncclComm);

unsafe impl Send for NcclComm {}
unsafe impl Sync for NcclComm {}

impl NcclComm {
    pub fn as_ptr(&self) -> ncclComm_t {
        self.0
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_null() {
                cudarc::nccl::result::comm_destroy(self.0).ok();
            }
        }
    }
}

pub struct NcclExtension;

#[derive(Debug, Clone)]
pub struct NcclInit {
    pub id: i32,
    pub dev_count: i32,
    pub uid: ncclUniqueId,
}

impl ExtType for NcclInit {
    type Insert = NcclComm;

    fn init(self) -> Self::Insert {
        let mut comm = MaybeUninit::uninit();
        let comm = unsafe {
            cudarc::nccl::result::comm_init_rank(
                comm.as_mut_ptr(),
                self.dev_count,
                self.uid,
                self.id
            ).unwrap();
            comm.assume_init()
        };
        NcclComm(comm)
    }
}

impl ClientExtention for NcclExtension {
    type ClientHandle = NcclClientHandle;
    type ServerHandle = NcclServerHandle;
    type InitType = NcclInit;
    type ReturnVal = ();
    type Fns = fn(Self::ServerHandle) -> Result<(), ExtensionError>;
    const EXTENSION_NAME: &'static str = "cuda_nccl";
}

#[derive(new, Debug, Clone)]
pub struct NcclClientHandle {
    pub input: Option<Binding>,
    pub output: Option<Binding>,
    pub device_count: usize,
    pub nccl_type: ncclDataType_t,
}

pub struct NcclServerHandle {
    pub input: Option<*const ::core::ffi::c_void>,
    pub output: Option<*mut std::ffi::c_void>,
    pub dev_count: usize,
    pub ty: ncclDataType_t,
    pub comm: ncclComm_t,
    pub stream: cudarc::driver::sys::CUstream,
}

unsafe impl Send for NcclServerHandle {}

impl NcclServerHandle {
    pub fn all_reduce(self, op: ReduceOp) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::all_reduce(
                self.input.ok_or_else(|| ExtensionError::InvalidHandle("Input required".into()))?,
                self.output.ok_or_else(|| ExtensionError::InvalidHandle("Output required".into()))?,
                self.dev_count,
                self.ty,
                op.convert(),
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("all_reduce: {:?}", e)))
        }
    }

    pub fn broadcast(self, root: i32) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::broadcast(
                self.input.ok_or_else(|| ExtensionError::InvalidHandle("Input required".into()))?,
                self.output.ok_or_else(|| ExtensionError::InvalidHandle("Output required".into()))?,
                self.dev_count,
                self.ty,
                root,
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("broadcast: {:?}", e)))
        }
    }

    pub fn reduce(self, op: ReduceOp, root: i32) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::reduce(
                self.input.ok_or_else(|| ExtensionError::InvalidHandle("Input required".into()))?,
                self.output.ok_or_else(|| ExtensionError::InvalidHandle("Output required".into()))?,
                self.dev_count,
                self.ty,
                op.convert(),
                root,
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("reduce: {:?}", e)))
        }
    }

    pub fn reduce_scatter(self, op: ReduceOp) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::reduce_scatter(
                self.input.ok_or_else(|| ExtensionError::InvalidHandle("Input required".into()))?,
                self.output.ok_or_else(|| ExtensionError::InvalidHandle("Output required".into()))?,
                self.dev_count,
                self.ty,
                op.convert(),
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("reduce_scatter: {:?}", e)))
        }
    }

    pub fn all_gather(self) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::all_gather(
                self.input.ok_or_else(|| ExtensionError::InvalidHandle("Input required".into()))?,
                self.output.ok_or_else(|| ExtensionError::InvalidHandle("Output required".into()))?,
                self.dev_count,
                self.ty,
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("all_gather: {:?}", e)))
        }
    }

    pub fn send(self, peer: i32) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::send(
                self.input.ok_or_else(|| ExtensionError::InvalidHandle("Input required".into()))?,
                self.dev_count,
                self.ty,
                peer,
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("send: {:?}", e)))
        }
    }

    pub fn recv(self, peer: i32) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::recv(
                self.output.ok_or_else(|| ExtensionError::InvalidHandle("Output required".into()))?,
                self.dev_count,
                self.ty,
                peer,
                self.comm,
                self.stream as *mut cudarc::nccl::sys::CUstream_st,
            )
            .map(|_| ())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("recv: {:?}", e)))
        }
    }

    pub fn create_custom_pre_mul_sum(
        scalar: *mut ::core::ffi::c_void,
        datatype: ncclDataType_t,
        residence: ncclScalarResidence_t,
        comm: ncclComm_t,
    ) -> Result<ncclRedOp_t, ExtensionError> {
        unsafe {
            let mut op = MaybeUninit::uninit();
            cudarc::nccl::result::reduce_op_create_pre_mul_sum(
                op.as_mut_ptr(),
                scalar,
                datatype,
                residence,
                comm,
            )
            .map(|_| op.assume_init())
            .map_err(|e| ExtensionError::ExecutionFailed(format!("create_custom_pre_mul_sum: {:?}", e)))
        }
    }

    pub fn destroy_custom_op(op: ncclRedOp_t, comm: ncclComm_t) -> Result<(), ExtensionError> {
        unsafe {
            cudarc::nccl::result::reduce_op_destroy(op, comm)
                .map(|_| ())
                .map_err(|e| ExtensionError::ExecutionFailed(format!("destroy_custom_op: {:?}", e)))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ReduceOp {
    Sum,
    Prod,
    Max,
    Min,
    Avg,
    Custom(ncclRedOp_t),
}

impl ReduceOp {
    fn convert(&self) -> ncclRedOp_t {
        match self {
            ReduceOp::Sum => cudarc::nccl::sys::ncclRedOp_t::ncclSum,
            ReduceOp::Prod => cudarc::nccl::sys::ncclRedOp_t::ncclProd,
            ReduceOp::Max => cudarc::nccl::sys::ncclRedOp_t::ncclMax,
            ReduceOp::Min => cudarc::nccl::sys::ncclRedOp_t::ncclMin,
            ReduceOp::Avg => cudarc::nccl::sys::ncclRedOp_t::ncclAvg,
            ReduceOp::Custom(op) => *op,
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub enum ScalarResidence {
    Device,
    Host,
}

impl ScalarResidence {
    pub fn to_nccl(&self) -> ncclScalarResidence_t {
        match self {
            ScalarResidence::Device => cudarc::nccl::sys::ncclScalarResidence_t::ncclScalarDevice,
            ScalarResidence::Host => cudarc::nccl::sys::ncclScalarResidence_t::ncclScalarHostImmediate,
        }
    }
}
