use cgrm::blocks::needs_cgrm_backpack;
use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;

#[test]
fn crate_exports_engine_and_router() {
    assert!(needs_cgrm_backpack("Pendulum L = 145 +/- 0.4 cm"));
    assert!(!needs_cgrm_backpack("Hello, how are you?"));
    for question in ["Un condensador de 47 uF guarda 3 mC", "¿Qué corriente pasa por 220 Ω a 12 V?", "Cae desde 20 metros"] {
        assert!(needs_cgrm_backpack(question), "{question}");
    }
    for chat in ["La reunión es de 9 a 11", "See you at 5 pm", "Tengo 3 gatos", "It takes 10k steps"] {
        assert!(!needs_cgrm_backpack(chat), "{chat}");
    }
    let mut eng = CgrmEngine::new(CgrmModel::new(16));
    let res = eng.execute_json(r#"{"op":"eval","code":"2 + 2"}"#);
    assert_eq!(res["ok"], true);
    assert_eq!(res["value"].as_f64().unwrap(), 4.0);
}
