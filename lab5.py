import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

print("Part-A")
print("")
die_faces = np.arange(1, 7)
probabilities = np.ones(6) / 6  
plt.figure(figsize=(7,4))
sns.barplot(x=die_faces, y=probabilities, color='skyblue')
plt.title("Probability Distribution of a Single Die Roll")
plt.xlabel("Die Face")
plt.ylabel("Probability")
plt.show()
print("1")
print("Type of distribution: Discrete Uniform Distribution")
print("Each face has equal probability = 1/6.\n")

N_uniform = 1_000_000
uniform_data = np.random.uniform(0, 1, N_uniform)
plt.figure(figsize=(7,4))
sns.histplot(uniform_data, bins=50, kde=True, color='lightgreen')
plt.title("Continuous Uniform Distribution U(0,1)")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()
print("2")
print("The histogram is flat, indicating a Uniform Distribution.\n")


normal_data = np.random.normal(0, 1, 10_000)
plt.figure(figsize=(7,4))
sns.histplot(normal_data, bins=50, kde=True, color='lightcoral')
plt.title("Standard Normal Distribution (mean=0, variance=1)")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()
print("3")
print("The plot shows the familiar bell-shaped Normal Distribution.\n")


p = 0.3
bernoulli_data = np.random.binomial(1, p, 10_000)  
plt.figure(figsize=(6,4))
sns.countplot(x=bernoulli_data, hue=bernoulli_data, palette="pastel", legend=False)
plt.title("Bernoulli Distribution (p=0.3)")
plt.xlabel("Outcome (0=Failure, 1=Success)")
plt.ylabel("Count")
plt.show()
proportion_clicks = np.mean(bernoulli_data)
print("4")
print(f"Proportion of visitors who clicked the feature: {proportion_clicks:.3f}")
print("Expected proportion ≈ 0.3\n")


n = 10
p = 0.5
binomial_data = np.random.binomial(n, p, 10_000)
plt.figure(figsize=(7,4))
sns.histplot(binomial_data, bins=range(0, 12), kde=False, color='lightblue')
plt.title("Binomial Distribution (n=10, p=0.5)")
plt.xlabel("Number of Heads in 10 Tosses")
plt.ylabel("Frequency")
plt.show()
most_likely_heads = np.argmax(np.bincount(binomial_data))
print("5")
print(f"Most likely number of heads in 10 tosses: {most_likely_heads}")
print("The distribution is symmetric around the expected value np = 5.\n")
print("Explanation: Because p=0.5, the probability of heads and tails is equal.\n")


mu = 3
poisson_data = np.random.poisson(mu, 10_000)
plt.figure(figsize=(7,4))
sns.histplot(poisson_data, bins=range(0, 11), kde=False, color='gold')
plt.title("Poisson Distribution (μ=3)")
plt.xlabel("Number of Calls per Hour")
plt.ylabel("Frequency")
plt.show()
most_likely_calls = np.argmax(np.bincount(poisson_data))
print("6")
print(f"Most likely number of calls in an hour: {most_likely_calls}")
print("The histogram shows a right-skewed discrete distribution centered around μ=3.\n")

print("Part-B")
print("")

normal_data = np.random.normal(0, 1, 10_000)
plt.figure(figsize=(7,4))
sns.histplot(normal_data, bins=50, kde=True, color='skyblue')
plt.title("Standard Normal Distribution (mean=0, variance=1)")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()
print("1")
print("Generated 10,000 random numbers from a Standard Normal Distribution.")
print("Shape: Bell curve centered around 0, symmetric on both sides.\n")

p = 0.3
bernoulli_data = np.random.binomial(1, p, 10_000)
plt.figure(figsize=(6,4))
sns.countplot(x=bernoulli_data, hue=bernoulli_data, palette="pastel", legend=False)
plt.title("Bernoulli Distribution (p=0.3)")
plt.xlabel("Outcome (0 = Failure, 1 = Success)")
plt.ylabel("Count")
plt.show()
prop_success = np.mean(bernoulli_data)
print("2")
print(f"Generated 10,000 Bernoulli trials with p={p}.")
print(f"Proportion of Success (1s): {prop_success:.3f}\n")

n = 10
p = 0.5
binomial_data = np.random.binomial(n, p, 10_000)
plt.figure(figsize=(7,4))
sns.histplot(binomial_data, bins=range(0, n+2), kde=False, color='lightgreen')
plt.title("Binomial Distribution (n=10, p=0.5)")
plt.xlabel("Number of Successes (Heads)")
plt.ylabel("Frequency")
plt.show()
most_likely = np.argmax(np.bincount(binomial_data))
print("3")
print(f"Generated 10,000 Binomial samples (n={n}, p={p}).")
print(f"Most likely number of successes: {most_likely}")
print("Shape is symmetric around np = 5, due to equal chance of success/failure.\n")

mu = 3
poisson_data = np.random.poisson(mu, 10_000)
plt.figure(figsize=(7,4))
sns.histplot(poisson_data, bins=range(0, 12), kde=False, color='salmon')
plt.title("Poisson Distribution (μ=3)")
plt.xlabel("Number of Events (per interval)")
plt.ylabel("Frequency")
plt.show()
mode_poisson = np.argmax(np.bincount(poisson_data))
print("4")
print(f"Generated 10,000 Poisson samples with μ={mu}.")
print(f"Most likely number of events per interval: {mode_poisson}")
print("Shape: Discrete, right-skewed, centered around μ=3.\n")




