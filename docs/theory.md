# 理论推导要点

## 1. Policy Gradient 与 Baseline

目标函数为

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right].
$$

由对数导数技巧（log-derivative trick）可得：

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T}\nabla_\theta\log\pi_\theta(a_t|s_t)G_t\right],
$$

其中 $G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k$。

引入与动作无关的 baseline $b(s_t)$ 不改变期望梯度：

$$
\mathbb{E}_{a_t\sim\pi_\theta(\cdot|s_t)}\left[\nabla_\theta\log\pi_\theta(a_t|s_t)b(s_t)\right]=0.
$$

于是：

$$
\nabla_\theta J(\theta)=\mathbb{E}\left[\sum_t \nabla_\theta\log\pi_\theta(a_t|s_t)\left(G_t-b(s_t)\right)\right],
$$

令 $b(s_t)=V^\pi(s_t)$ 则得到 Advantage 形式：

$$
\nabla_\theta J(\theta)=\mathbb{E}\left[\sum_t \nabla_\theta\log\pi_\theta(a_t|s_t)A^\pi(s_t,a_t)\right].
$$

## 2. GAE 推导与偏差-方差权衡

定义 TD 残差：

$$
\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t).
$$

GAE 估计量定义为：

$$
\hat{A}_t^{\text{GAE}(\gamma,\lambda)}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}^V.
$$

当 $\lambda=0$ 时，退化为一步 TD，偏差较大但方差小；当 $\lambda\to1$ 时，逼近 Monte Carlo 优势，偏差小但方差大。实践中常设 $\lambda\in[0.95,0.98]$。

## 3. PPO Clipped Objective

概率比定义：

$$
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}.
$$

PPO-Clip 目标：

$$
L^{\text{CLIP}}(\theta)=\mathbb{E}\left[\min\left(r_t(\theta)\hat{A}_t,\;\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t\right)\right].
$$

该目标通过截断概率比限制策略更新幅度，显著缓解 REINFORCE 中“单次更新过猛导致崩溃”的问题。
