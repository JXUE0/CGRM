//! CGRM (Clifford Geometric Relational Model) — Native Rust deterministic `float64`
//! scientific verifier library crate.
//!
//! Exposes SI dimensional analysis, CODATA 2022 constants, IUPAC 118-element periodic table,
//! `Cl(0,0,1)` dual-number automatic differentiation, Newton-Raphson `solve`, Gauss-Legendre
//! `integrate`, inverse trigonometric, hyperbolic, gamma and error functions, statistics,
//! least-squares fits and tests on lists of data, 32-bit bitwise operations, Sherman-Morrison associative memory, and the
//! headless OpenAI-compatible backpack proxy helpers.

pub mod data;
pub mod dsl;
pub mod dual;
pub mod engine;
pub mod guide;
pub mod laws;
pub mod mcp;
pub mod model;
#[cfg(not(target_arch = "wasm32"))]
pub mod proxy;
#[cfg(target_arch = "wasm32")]
pub mod web;
mod clock;
pub mod schema;
pub mod science;
pub mod special;
pub mod spread;
pub mod stats;
