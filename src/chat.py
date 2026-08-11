from src.rag_pipeline import ask_question


def main():

    print("=" * 60)
    print("Multi-Source RAG Chatbot")
    print("Type 'exit' to quit")
    print("=" * 60)

    while True:

        question = input(
            "\nYou: "
        )

        if question.lower() == "exit":
            break

        try:

            answer, sources = ask_question(
                question
            )

            print(
                f"\nAssistant:\n{answer}"
            )

            print("\nSources:")

            for source in sources:
                print(
                    f"- {source}"
                )

        except Exception as e:

            print(
                f"Error: {e}"
            )


if __name__ == "__main__":
    main()