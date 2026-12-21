use inference_keel_core::{ReasoningEffort, ReasoningEfforts};

/// Known reasoning-effort values for the native OpenAI Responses API.
///
/// These are documented model capabilities, not availability for a particular
/// API key. The Models API does not publish an effort matrix. Unknown model IDs
/// return None, even if they resemble a documented model.
pub fn reasoning_efforts(model: &str) -> Option<ReasoningEfforts> {
    let (values, default): (&[&str], &str) = match model {
        // https://developers.openai.com/api/docs/models/gpt-6.3-astra
        // https://developers.openai.com/api/docs/guides/streaming-responses?api-mode=responses
        // https://developers.openai.com/api/docs/guides/reasoning?api-mode=responses
        // The Responses API supports max; Chat Completions differs.
        "gpt-6.3-astra" => (&["low", "medium", "high", "xhigh", "max"], "medium"),
        // https://developers.openai.com/api/docs/models/gpt-6.1-sol
        "gpt-6.1-sol" => (&["low", "medium", "high", "xhigh", "max"], "medium"),
        // https://developers.openai.com/api/docs/models/gpt-6-luna
        "gpt-6-luna" => (&["none", "low", "medium", "high", "xhigh", "max"], "medium"),
        // https://developers.openai.com/api/docs/models/gpt-5.4
        // Both the alias and this exact snapshot are present on the model page.
        "gpt-5.4" | "gpt-5.4-2026-03-05" => (&["none", "low", "medium", "high", "xhigh"], "none"),
        _ => return None,
    };
    Some(ReasoningEfforts {
        values: values
            .iter()
            .map(|name| ReasoningEffort::Named((*name).into()))
            .collect(),
        default: Some(ReasoningEffort::Named(default.into())),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(model: &str) -> (Vec<String>, Option<String>) {
        let result = reasoning_efforts(model).expect("documented model");
        let name = |effort| match effort {
            ReasoningEffort::Named(value) => value,
            #[allow(unreachable_patterns)]
            _ => panic!("unexpected non-named effort"),
        };
        (
            result.values.into_iter().map(name).collect(),
            result.default.map(name),
        )
    }

    #[test]
    fn astra_reports_responses_values_and_medium_default() {
        let (values, default) = names("gpt-6.3-astra");
        assert_eq!(values, ["low", "medium", "high", "xhigh", "max"]);
        assert_eq!(default.as_deref(), Some("medium"));
    }

    #[test]
    fn aliases_snapshots_and_other_models_keep_their_own_defaults() {
        let (luna, default) = names("gpt-6-luna");
        assert_eq!(luna, ["none", "low", "medium", "high", "xhigh", "max"]);
        assert_eq!(default.as_deref(), Some("medium"));
        let (legacy, default) = names("gpt-5.4");
        assert_eq!(legacy, ["none", "low", "medium", "high", "xhigh"]);
        assert_eq!(default.as_deref(), Some("none"));
        assert_eq!(names("gpt-5.4"), names("gpt-5.4-2026-03-05"));
    }

    #[test]
    fn no_model_name_heuristics_or_unverified_metadata() {
        for id in [
            "GPT-6.3-Astra",
            "gpt-6.3-astra-unknown-snapshot",
            "gpt-6.2-sol",
            "gpt-made-up",
            "ft:gpt-5.4:custom",
            "openai::gpt-6.3-astra",
        ] {
            assert!(reasoning_efforts(id).is_none(), "{id}");
        }
    }
}
