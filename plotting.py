import dnn
import matplotlib.pyplot as plt


def plot_test_results(test_results):
    """
    Plots the test results including loss and accuracy over epochs.

    Parameters:
    test_results (dict): A dictionary containing 'loss' and 'accuracy' lists.
    """
    epochs = range(1, len(test_results['loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, test_results['loss'], label='Loss', color='blue')
    plt.title('Test Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, test_results['accuracy'], label='Accuracy', color='green')
    plt.title('Test Accuracy over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()