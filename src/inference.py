import torch

from prompt import build_messages, INTENTS



def generate_response(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int = 16
) -> str:
    """
    Generate an intent label from the language model.
    """

    # Apply the Qwen3 chat template.
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True
    )

    # Move input tensors to the model's input device.
    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)

    # Generate the response.
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Extract only newly generated tokens.
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    # Decode the generated response.
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()


def predict_intent(
    model,
    tokenizer,
    text: str,
    examples: list[dict],
    n: int = 1
) -> str:
    """
    Predict the intent of a support ticket.
    """

    # Validate the number of few-shot examples.
    if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 3:
        raise ValueError("n must be an integer between 0 and 3")

    # Validate the input ticket.
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must be a non-empty string")

    # Build the model messages.
    messages = build_messages(
        text=text,
        examples=examples,
        n=n
    )

    # Generate the predicted intent.
    response = generate_response(
        model=model,
        tokenizer=tokenizer,
        messages=messages
    )

    # Normalize the generated label.
    prediction = response.strip()

    # Accept only predefined intent labels or null.
    if prediction in INTENTS or prediction == "null":
        return prediction

    # Return null for invalid model outputs.
    return "null"

