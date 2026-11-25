
import json
from pathlib import Path
from collections import Counter


# Define the project's root directory based on the current file location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Define the directory containing the dataset files.
DATA_DIR = PROJECT_ROOT / "data"

# Path to the final approved few-shot dataset containing 27 examples.
FEWSHOT_FILE = DATA_DIR / "fewshot_intent_27.jsonl"


# List of supported ticket intents.
# Each intent must contain exactly three examples in the few-shot dataset.
INTENTS = (
    "SystemError",
    "FunctionalIssue",
    "Guidance",
    "Modification",
    "Deletion",
    "Registration",
    "Tracking",
    "Activation",
    "Renewal",
)


def load_jsonl(file_path: str | Path) -> list[dict]:
    """Load records from a UTF-8 JSONL file."""

    # Convert the input path to a Path object.
    file_path = Path(file_path)

    # Initialize an empty list to store the loaded records.
    records = []

    # Check whether the specified dataset file exists.
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    # Open the file using UTF-8 encoding.
    # utf-8-sig also handles files containing a UTF-8 BOM.
    with file_path.open("r", encoding="utf-8-sig") as file:

        # Read the file line by line, keeping track of line numbers.
        for line_number, line in enumerate(file, start=1):

            # Skip empty or whitespace-only lines.
            if not line.strip():
                continue

            # Parse each line as a JSON object.
            try:
                record = json.loads(line)

            # Raise an informative error if the line contains invalid JSON.
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            # Ensure that each JSON record is a dictionary.
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number}"
                )

            # Add the validated JSON object to the records list.
            records.append(record)

    # Return all loaded records.
    return records


def validate_fewshot(records: list[dict]) -> None:
    """Validate the approved 27-example few-shot bank."""

    # Ensure that the dataset contains exactly 27 examples.
    if len(records) != 27:
        raise ValueError(
            f"Expected 27 examples, got {len(records)}"
        )

    # Count the number of examples belonging to each intent.
    counts = Counter()

    # Keep track of previously encountered input texts to detect duplicates.
    seen_texts = set()

    # Validate each record individually.
    for index, record in enumerate(records, start=1):

        # Define the exact fields required in each record.
        required = {"text", "intent"}

        # Ensure that no required field is missing and no extra field exists.
        if set(record) != required:
            raise ValueError(
                f"Invalid fields in record {index}: {set(record)}"
            )

        # Check that all required fields contain non-empty strings.
        for field in required:

            # Ensure that the field value is a string.
            if not isinstance(record[field], str):
                raise ValueError(
                    f"Invalid {field} in record {index}"
                )

            # Reject empty strings or values containing only whitespace.
            if not record[field].strip():
                raise ValueError(
                    f"Empty {field} in record {index}"
                )

        # Extract the intent assigned to the current example.
        intent = record["intent"]

        # Ensure that the intent belongs to the predefined intent list.
        if intent not in INTENTS:
            raise ValueError(
                f"Unknown intent in record {index}: {intent}"
            )

        # Normalize the input text by removing leading and trailing whitespace.
        text = record["text"].strip()

        # Check whether the same input text has already appeared.
        if text in seen_texts:
            raise ValueError(
                f"Duplicate text in record {index}"
            )

        # Register the current text to prevent duplicate examples.
        seen_texts.add(text)

        # Increment the count for the current intent.
        counts[intent] += 1

    # Verify that each intent contains exactly three examples.
    for intent in INTENTS:
        if counts[intent] != 3:
            raise ValueError(
                f"{intent}: expected 3, got {counts[intent]}"
            )


def load_fewshot(
    file_path: str | Path = FEWSHOT_FILE,
) -> list[dict]:
    """Read and validate the approved few-shot examples."""

    # Load all records from the specified JSONL file.
    records = load_jsonl(file_path)

    # Validate the dataset structure, content, and intent distribution.
    validate_fewshot(records)

    # Return the dataset only after all validation checks have passed.
    return records


if __name__ == "__main__":

    # Load the approved few-shot dataset and validate its contents.
    records = load_fewshot()

    # Display the total number of successfully loaded examples.
    print(f"Loaded {len(records)} few-shot examples")

    # Calculate and display the number of examples in each intent.
    for intent, count in Counter(
        record["intent"] for record in records
    ).items():
        print(f"{intent}: {count}")