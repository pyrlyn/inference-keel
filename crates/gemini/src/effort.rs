//! Documented GenerateContent thinking levels. Google v1beta model discovery
//! exposes a thinking-support Boolean, not allowed/default levels.
//!
//! Sources:
//! - https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta
//! - https://ai.google.dev/api/generate-content#ThinkingConfig
//! - https://github.com/googleapis/js-genai/blob/main/codegen_instructions.md#gemini-3
//! - https://ai.google.dev/gemini-api/docs/thinking#thinking-levels
use inference_keel_core::{ReasoningEffort, ReasoningEfforts};

/// Known named levels for exact Gemini Developer API GenerateContent model IDs.
///
/// Names are lowercase SDK labels; GenerateContent uses uppercase wire enum values.
/// Unknown models or numeric-only `thinkingBudget` controls are not inferred.
/// Interactions-only model support does not establish GenerateContent support.
pub fn reasoning_efforts(model: &str) -> Option<ReasoningEfforts> {
    let levels: &[&str] = match model {
        "gemini-3-pro-preview" => &["low", "high"],
        "gemini-3-flash-preview" => &["minimal", "low", "medium", "high"],
        _ => return None,
    };
    Some(ReasoningEfforts {
        values: levels
            .iter()
            .map(|&level| ReasoningEffort::Named(level.into()))
            .collect(),
        default: Some(ReasoningEffort::Named("high".into())),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(levels: &[&str]) -> Vec<ReasoningEffort> {
        levels
            .iter()
            .map(|&level| ReasoningEffort::Named(level.into()))
            .collect()
    }

    #[test]
    fn native_generate_content_offers_different_named_levels_by_model() {
        for (model, levels) in [
            ("gemini-3-pro-preview", &["low", "high"][..]),
            (
                "gemini-3-flash-preview",
                &["minimal", "low", "medium", "high"][..],
            ),
        ] {
            let actual = reasoning_efforts(model).unwrap();
            assert_eq!(actual.values, names(levels));
            assert_eq!(actual.default, Some(ReasoningEffort::Named("high".into())));
        }
    }

    #[test]
    fn unknown_aliases_and_numeric_budget_are_not_reported_as_named_levels() {
        for model in [
            "gemini-3-pro-preview-new",
            "gemini-flash-latest",
            "models/gemini-3-pro-preview",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-helium",
            "",
        ] {
            assert!(reasoning_efforts(model).is_none(), "{model}");
        }
    }
}
