
from dataset import load_fewshot
from model import load_model
from inference import predict_intent


def main():

    # Load the few-shot examples.
    examples = load_fewshot()

    # Load the language model and tokenizer.
    model, tokenizer = load_model()

    # Define the input ticket.
    ticket = "مبلغ سند اشتباه ثبت شده، لطفاً اصلاح کنید."

    # Predict the ticket intent.
    prediction = predict_intent(
        model=model,
        tokenizer=tokenizer,
        text=ticket,
        examples=examples,
        n=1
    )

    # Display the prediction.
    print("Ticket:", ticket)
    print("Predicted Intent:", prediction)


if __name__ == "__main__":
    main()
