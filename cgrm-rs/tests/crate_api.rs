use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use cgrm::proxy::needs_cgrm_backpack;

#[test]
fn crate_exports_engine_and_router() {
    assert!(needs_cgrm_backpack("Pendulum L = 145 +/- 0.4 cm"));
    assert!(!needs_cgrm_backpack("Hello, how are you?"));
    let mut eng = CgrmEngine::new(CgrmModel::new(16));
    let res = eng.execute_json(r#"{"op":"eval","code":"2 + 2"}"#);
    assert_eq!(res["ok"], true);
    assert_eq!(res["value"].as_f64().unwrap(), 4.0);
}
