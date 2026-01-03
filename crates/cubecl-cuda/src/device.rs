use std::{collections::HashMap, hash::Hash, sync::{LazyLock, RwLock}};
use cubecl_common::device::{Device, DeviceId};
use cudarc::nccl::sys::ncclUniqueId;

// It is not clear if CUDA has a limit on the number of bindings it can hold at
// any given time, but it's highly unlikely that it's more than this. We can
// also assume that we'll never have more than this many bindings in flight,
// so it's 'safe' to store only this many bindings.
pub const CUDA_MAX_BINDINGS: u32 = 1024;

static NCCL_UIDS: LazyLock<RwLock<HashMap<u16, ncclUniqueId>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

    #[derive(new, Clone, PartialEq, Eq, Hash, Default)]
    pub struct CudaDevice {
        pub(crate) group_id: u16,
        pub(crate) nccl_uid: Option<ncclUniqueId>,
        pub index: usize,
    }

impl core::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Cuda({})", self.index)
    }
}

impl Device for CudaDevice {
    fn from_id(device_id: DeviceId) -> Self {
        let group_id = device_id.type_id;

        // Erst lesen versuchen
        {
            let map = NCCL_UIDS.read().unwrap();
            if let Some(uid) = map.get(&group_id) {
                return Self {
                    group_id,
                    nccl_uid: Some(*uid),
                    index: device_id.index_id as usize,
                };
            }
        }

        // Nicht gefunden -> neu erstellen mit write lock
        let mut map = NCCL_UIDS.write().unwrap();

        // Double-check pattern
        let uid = *map.entry(group_id)
            .or_insert_with(|| cudarc::nccl::result::get_uniqueid().unwrap());

        Self {
            group_id,
            nccl_uid: Some(uid),
            index: device_id.index_id as usize,
        }
    }

    fn to_id(&self) -> DeviceId {
        DeviceId {
            type_id: self.group_id,
            index_id: self.index as u32,
        }
    }

    fn device_count(_type_id: u16) -> usize {
        cudarc::driver::CudaContext::device_count().unwrap_or(0) as usize
    }
}
