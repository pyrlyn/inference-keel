use inference_keel::{Capability, Client, Provider};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let provider = match args.next().as_deref() {
        Some("openai") => Provider::OpenAi,
        Some("anthropic") => Provider::Anthropic,
        Some("gemini") => Provider::Gemini,
        Some("ollama") => Provider::Ollama,
        _ => {
            return Err(
                "usage: discover <openai|anthropic|gemini|ollama> [model-for-effort]".into(),
            );
        }
    };
    let client = Client::new()?;
    if let Some(model) = args.next() {
        client.require(provider, Capability::ReasoningEffortDiscovery)?;
        match client.reasoning_efforts(provider, &model).await? {
            Some(profile) => {
                println!("values: {:?}", profile.values);
                println!("default: {:?}", profile.default);
            }
            None => println!("No reasoning effort profile is known for {model}"),
        }
    } else {
        let models = client.list_models(provider).await?;
        if models.is_empty() {
            println!("No models reported by {provider:?}");
        }
        for model in models {
            println!("{}", model.id);
        }
    }
    Ok(())
}
