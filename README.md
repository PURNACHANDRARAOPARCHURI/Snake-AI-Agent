# 🐍 Snake AI using Dueling Deep Q-Network (DQN)

This project implements a **Reinforcement Learning-based Snake Game AI** using a **Dueling Deep Q-Network (DQN)**.
The agent learns to play Snake by interacting with the environment and improving its policy over time.

---

## 🚀 Features

* 🧠 Dueling DQN Architecture (Value + Advantage streams)
* 🎮 Custom Snake environment using Pygame
* 📊 Training metrics visualization (Score, Mean Score, Loss, Epsilon)
* 🎥 Gameplay recording (last episodes)
* ⚡ Experience Replay for stable learning
* 🎯 Early stopping when performance improves

---

## 🏗️ Project Structure

```
├── train.py        # Main training loop
├── agent.py        # RL agent (DQN logic)
├── model.py        # Neural network (Dueling DQN)
├── game.py         # Snake game environment
├── plot.py         # Metrics visualization
├── baseline.py     # Random agent evaluation (optional)
├── dueling_dqn_snake.pth  # Saved trained model
├── training_metrics_final.png # Final training graphs
├── snake_agent.avi # Gameplay recording
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/snake-rl-dqn.git
cd snake-rl-dqn
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the agent

```bash
python train.py
```

---

## 📊 Output

After training, the following will be generated:

* 📈 `training_metrics_final.png`

  * Episode vs Score
  * Mean Score
  * Loss Curve
  * Epsilon Decay
  * Score Distribution

* 🎥 `snake_agent.avi`

  * Gameplay of trained agent

* 💾 `dueling_dqn_snake.pth`

  * Saved trained model

---

## 🧠 Model Details

* **Architecture**: Dueling Deep Q Network
* **Input**: Game state representation
* **Output**: Q-values for actions (straight, left, right)
* **Optimizer**: Adam
* **Loss Function**: Smooth L1 Loss

---

## 🎯 Training Strategy

* Experience Replay Buffer
* Target Network for stability
* Epsilon-Greedy exploration
* Reward shaping:

  * +30 → Eating food
  * +1 → Moving closer to food
  * -1 → Moving away
  * -20 → Collision

---

## 📈 Performance

* Training Episodes: 800
* Expected Mean Score: **30–60+**
* Peak Score: **50–100+**

---

## 🔥 Future Improvements

* Prioritized Experience Replay
* Double DQN
* N-step Learning
* Improved state representation
* Hyperparameter tuning

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork and improve the project.

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 🙌 Acknowledgements

* Reinforcement Learning concepts from DeepMind DQN research
* PyTorch for deep learning framework
* Pygame for game environment

---

## 📬 Contact

For questions or collaboration:
**Your Name** – [your.email@example.com](mailto:your.email@example.com)
