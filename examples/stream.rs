use futures_util::StreamExt;
use inference_keel::{Client, Provider};
use std::io::{self, Write};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let provider = match args.next().as_deref() {
        Some("openai") => Provider::OpenAi,
        Some("anthropic") => Provider::Anthropic,
        Some("gemini") => Provider::Gemini,
        Some("ollama") => Provider::Ollama,
        _ => return Err("usage: stream <openai|anthropic|gemini|ollama> <model> <prompt>".into()),
    };
    let model = args.next().ok_or("missing model name")?;
    let prompt = args.next().ok_or("missing prompt")?;
    let client = Client::new()?;
    let mut stream = client.stream_text(provider, &model, &prompt).await?;
    while let Some(delta) = stream.next().await {
        print!("{}", delta?);
        io::stdout().flush()?;
    }
    println!();
    Ok(())
}
