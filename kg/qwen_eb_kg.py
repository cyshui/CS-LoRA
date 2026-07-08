if __package__:
    from .embedding_kg import main
else:
    from embedding_kg import main


if __name__ == "__main__":
    main("qwen_eb")
