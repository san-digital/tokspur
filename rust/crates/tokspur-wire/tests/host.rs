//! Host decisions exercised without changing the native worker.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

#[path = "host/draft.rs"]
mod draft;
#[path = "host/group.rs"]
mod group;
#[path = "host/owner.rs"]
mod owner;
#[path = "host/prefix.rs"]
mod prefix;
#[path = "host/reference.rs"]
mod reference;
