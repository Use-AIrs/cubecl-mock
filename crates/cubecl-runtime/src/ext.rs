#![allow(missing_docs)]
use cubecl_common::stream_id::StreamId;

use crate::server::ComputeServer;

pub trait ExtType {
    type Insert: Send + Sync;

    fn init(self) -> Self::Insert;
}

pub trait ClientExtention: Send + Sync + 'static {
    type ClientHandle: Send;
    type ServerHandle: Send;
    type InitType: ExtType;
    type ReturnVal;
    type Fns: FnOnce(Self::ServerHandle) -> Result<Self::ReturnVal, ExtensionError>;
    const EXTENSION_NAME: &'static str;
}

/// Trait das Server implementieren wenn sie eine Extension unterstützen
pub trait SupportsExt<SE: ClientExtention>: ComputeServer {
    fn init_type(
        &mut self,
        ext_type: SE::InitType,
        steam: StreamId
    ) -> Result<(), ExtensionError>;

    fn ext_fn<F>(
        &mut self,
        client_handle: SE::ClientHandle,
        stream_id: StreamId,
        op: SE::Fns,
    ) -> Result<SE::ReturnVal, ExtensionError>;
}

/// Error type für Extensions
#[derive(Debug)]
pub enum ExtensionError {
    NotSupported(&'static str),
    NotInitialized(String),
    ExecutionFailed(String),
    InvalidHandle(String),
}
