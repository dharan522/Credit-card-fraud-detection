import matplotlib.pyplot as plt
import seaborn as sns

def fraud_distribution(df):
    plt.figure()
    sns.countplot(x='Class', data=df)
    plt.title("Fraud vs Non-Fraud Transactions")
    plt.savefig("visuals/fraud_distribution.png")
    plt.close()
