# 🧠 Neural Network From Scratch in C++

This project implements a **simple feedforward neural network from scratch using pure C++**.  
No external ML libraries are used — all computations such as forward propagation, activation functions, backpropagation, and gradient descent are implemented manually.

The neural network is trained to learn the **XOR logical function**, which is a classic non-linear problem used to demonstrate the power of hidden layers.

---

## 🚀 Features

✅ Pure C++ implementation  
✅ No external dependencies  
✅ Manual Forward Propagation  
✅ Manual Backpropagation  
✅ Gradient Descent Optimization  
✅ tanh activation in hidden layer  
✅ sigmoid activation in output layer  
✅ Mean Squared Error loss  
✅ Training progress visualization via console logs  

---

## 🧩 Network Architecture
- Input Layer : 2 neurons
- Hidden Layer : 2 neurons (tanh activation)
- Output Layer : 1 neuron (sigmoid activation)

---


This architecture is sufficient to solve the **XOR classification problem**, which is not linearly separable.

---

## 📊 Dataset Used

The network is trained on XOR truth table:

| Input 1 | Input 2 | Output |
|--------|--------|--------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

---

## ⚙️ How It Works

### Forward Propagation
1. Input is multiplied with weights
2. Bias is added
3. Hidden layer uses **tanh activation**
4. Output layer uses **sigmoid activation**

### Backpropagation
1. Error is calculated using **Mean Squared Error**
2. Output gradients are computed
3. Hidden layer gradients are derived using chain rule
4. Weights and biases are updated using **Gradient Descent**

---

## 🏋️ Training

The network is trained for **10,000 epochs** with a learning rate of **0.1**.

Training loss is printed every **1000 epochs**.

---

## ▶️ How to Run

### Compile

```bash
g++ Neural_network.cpp -o nn
./nn
```
---

## 📈 Expected Output

After training, the network should output values close to: <br>
0 XOR 0 ≈ 0 <br>
0 XOR 1 ≈ 1 <br>
1 XOR 0 ≈ 1 <br>
1 XOR 1 ≈ 0 <br>

---

# 👨‍💻 Author

- ***Rajesh Phulwaria***

If you like this project, feel free to ⭐ the repository.

---