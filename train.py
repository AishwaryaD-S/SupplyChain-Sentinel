from sentinel.model import train_and_save

if __name__ == "__main__":
    _, metrics = train_and_save()
    print("Training complete. Held-out metrics:")
    for key, value in metrics.items():
        if isinstance(value, float): print(f"{key}: {value:.4f}")
    print(f"Source: {metrics['source']}")
