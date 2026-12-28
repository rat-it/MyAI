# MyAI — Complete AI, ML, Deep Learning, GenAI & Agentic AI Study Repo

A beginner-friendly, interview-ready repository for learning and revising **Machine Learning (ML)**, **Deep Learning (DL)**, **AI / Generative AI (AI)**, and **Agentic AI (A-AI)**.

> **Total notebooks:** **70** (60 clean with 0 saved errors, **195 embedded PNG diagrams & benchmark charts**).  
> Every newly added notebook runs **100% offline** with **PyTorch (CPU) + scikit-learn + NumPy + Matplotlib** — no API keys, no Ollama server, no internet downloads required — and also opens cleanly in **Google Colab**.

---

## Suggested Learning Order

```text
1. ML (Foundations, Algorithms, Evaluation, Tabular Mastery)
      └── 2. DL (Neural Nets, Vision, Sequences, Transformers, Diffusion, Optimization)
             └── 3. AI / Gen-AI (LLMs, Prompting, Embeddings, RAG, LoRA/QLoRA, DPO, Evals, Serving)
                    └── 4. Agentic AI (ReAct, Tool Calling, Memory, Multi-Agent, MCP, Agentic RAG, Safety)
```

**Priority tiers used below:**
- **P0 (Must-Know):** Core fundamentals asked in almost every interview & used in nearly every project.
- **P1 (High Relevance):** Modern production skills that separate strong candidates from beginners.
- **P2 (Specialized):** Domain-specific or deeper systems topics to master after P0/P1.

---

## 1. Machine Learning (`ML/`) — 30 Notebooks (30/30 Clean)

| Priority | Concept | Notebook | Colab | Status |
| :-: | :--- | :--- | :-: | :-: |
| P0 | Math Foundations (LA, Calc, Bayes, KL) | [`ML/ML Concepts/ML_Math_Foundations.ipynb`](ML/ML%20Concepts/ML_Math_Foundations.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/ML_Math_Foundations.ipynb) | NEW / OK |
| P0 | Data Preprocessing, EDA & Leakage | [`ML/ML Concepts/DataPreprocessing_and_EDA.ipynb`](ML/ML%20Concepts/DataPreprocessing_and_EDA.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/DataPreprocessing_and_EDA.ipynb) | NEW / OK |
| P0 | Bias-Variance Tradeoff | [`ML/ML Concepts/BiasVarianceTradeoff.ipynb`](ML/ML%20Concepts/BiasVarianceTradeoff.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/BiasVarianceTradeoff.ipynb) | OK |
| P0 | Cross-Validation | [`ML/ML Concepts/CrossValidation.ipynb`](ML/ML%20Concepts/CrossValidation.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/CrossValidation.ipynb) | OK |
| P0 | Model Evaluation Metrics | [`ML/ML Concepts/ModelEvaluation.ipynb`](ML/ML%20Concepts/ModelEvaluation.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/ModelEvaluation.ipynb) | OK |
| P0 | Regularization (L1/L2/ElasticNet) | [`ML/ML Concepts/RegularizationTechniques.ipynb`](ML/ML%20Concepts/RegularizationTechniques.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/RegularizationTechniques.ipynb) | OK |
| P0 | Linear Regression | [`ML/Supervised ML Algorithms/1_LinearRegression.ipynb`](ML/Supervised%20ML%20Algorithms/1_LinearRegression.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/1_LinearRegression.ipynb) | OK |
| P0 | Logistic Regression | [`ML/Supervised ML Algorithms/2_LogisticRegression.ipynb`](ML/Supervised%20ML%20Algorithms/2_LogisticRegression.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/2_LogisticRegression.ipynb) | OK |
| P0 | Ridge & Lasso Regression | [`ML/Supervised ML Algorithms/Ridge_Lasso_Regression.ipynb`](ML/Supervised%20ML%20Algorithms/Ridge_Lasso_Regression.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/Ridge_Lasso_Regression.ipynb) | OK |
| P0 | Decision Trees | [`ML/Supervised ML Algorithms/DecisionTree.ipynb`](ML/Supervised%20ML%20Algorithms/DecisionTree.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/DecisionTree.ipynb) | OK |
| P0 | Random Forest | [`ML/Supervised ML Algorithms/RandomForest.ipynb`](ML/Supervised%20ML%20Algorithms/RandomForest.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/RandomForest.ipynb) | OK |
| P0 | Gradient Boosting | [`ML/Supervised ML Algorithms/GradientBoosting.ipynb`](ML/Supervised%20ML%20Algorithms/GradientBoosting.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/GradientBoosting.ipynb) | OK |
| P0 | Ensemble Methods (Bag/Boost/Stack) | [`ML/Supervised ML Algorithms/EnsembleMethods_Bagging_Boosting_Stacking.ipynb`](ML/Supervised%20ML%20Algorithms/EnsembleMethods_Bagging_Boosting_Stacking.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/EnsembleMethods_Bagging_Boosting_Stacking.ipynb) | NEW / OK |
| P0 | K-Means Clustering | [`ML/Unsupervised ML Algorithms/KMeansClustering.ipynb`](ML/Unsupervised%20ML%20Algorithms/KMeansClustering.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/KMeansClustering.ipynb) | OK |
| P0 | PCA (Dimensionality Reduction) | [`ML/Unsupervised ML Algorithms/PCA.ipynb`](ML/Unsupervised%20ML%20Algorithms/PCA.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/PCA.ipynb) | OK |
| P1 | Feature Engineering | [`ML/ML Concepts/FeatureEngineering.ipynb`](ML/ML%20Concepts/FeatureEngineering.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/FeatureEngineering.ipynb) | OK |
| P1 | Hyperparameter Tuning & Nested CV | [`ML/ML Concepts/HyperparameterTuning_and_ModelSelection.ipynb`](ML/ML%20Concepts/HyperparameterTuning_and_ModelSelection.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/HyperparameterTuning_and_ModelSelection.ipynb) | NEW / OK |
| P1 | Imbalanced Data, SMOTE & PR-AUC | [`ML/ML Concepts/ImbalancedData_and_Sampling.ipynb`](ML/ML%20Concepts/ImbalancedData_and_Sampling.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/ImbalancedData_and_Sampling.ipynb) | NEW / OK |
| P1 | Explainability (SHAP, LIME, PDP) | [`ML/ML Concepts/Explainability_SHAP_LIME.ipynb`](ML/ML%20Concepts/Explainability_SHAP_LIME.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/Explainability_SHAP_LIME.ipynb) | NEW / OK |
| P1 | Support Vector Machines (SVM) | [`ML/Supervised ML Algorithms/SupportVectorMachine.ipynb`](ML/Supervised%20ML%20Algorithms/SupportVectorMachine.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/SupportVectorMachine.ipynb) | OK |
| P1 | K-Nearest Neighbors (KNN) | [`ML/Supervised ML Algorithms/KNearestNeighbors.ipynb`](ML/Supervised%20ML%20Algorithms/KNearestNeighbors.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/KNearestNeighbors.ipynb) | OK |
| P1 | Naive Bayes | [`ML/Supervised ML Algorithms/NaiveBayes.ipynb`](ML/Supervised%20ML%20Algorithms/NaiveBayes.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/NaiveBayes.ipynb) | OK |
| P1 | Neural Network (MLP Intro) | [`ML/Supervised ML Algorithms/NeuralNetwork.ipynb`](ML/Supervised%20ML%20Algorithms/NeuralNetwork.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Supervised%20ML%20Algorithms/NeuralNetwork.ipynb) | OK |
| P1 | DBSCAN | [`ML/Unsupervised ML Algorithms/DBSCAN.ipynb`](ML/Unsupervised%20ML%20Algorithms/DBSCAN.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/DBSCAN.ipynb) | OK |
| P1 | Hierarchical Clustering | [`ML/Unsupervised ML Algorithms/HierarchicalClustering.ipynb`](ML/Unsupervised%20ML%20Algorithms/HierarchicalClustering.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/HierarchicalClustering.ipynb) | OK |
| P1 | t-SNE & Manifold Learning | [`ML/Unsupervised ML Algorithms/tSNE_and_DimensionalityReduction.ipynb`](ML/Unsupervised%20ML%20Algorithms/tSNE_and_DimensionalityReduction.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/tSNE_and_DimensionalityReduction.ipynb) | NEW / OK |
| P1 | Classical Anomaly Detection | [`ML/Unsupervised ML Algorithms/AnomalyDetection_Classical.ipynb`](ML/Unsupervised%20ML%20Algorithms/AnomalyDetection_Classical.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/AnomalyDetection_Classical.ipynb) | NEW / OK |
| P2 | Recommendation Systems (CF & SVD) | [`ML/ML Concepts/RecommendationSystems.ipynb`](ML/ML%20Concepts/RecommendationSystems.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/RecommendationSystems.ipynb) | NEW / OK |
| P2 | Classical Time Series Forecasting | [`ML/ML Concepts/TimeSeries_Classical_ML.ipynb`](ML/ML%20Concepts/TimeSeries_Classical_ML.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/ML%20Concepts/TimeSeries_Classical_ML.ipynb) | NEW / OK |
| P2 | AutoEncoder (Unsupervised Intro) | [`ML/Unsupervised ML Algorithms/AutoEncoder.ipynb`](ML/Unsupervised%20ML%20Algorithms/AutoEncoder.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/ML/Unsupervised%20ML%20Algorithms/AutoEncoder.ipynb) | OK |

---

## 2. Deep Learning (`DL/`) — 19 Notebooks (9 Clean, 10 Legacy TF Errors)

| Priority | Concept | Notebook | Colab | Status |
| :-: | :--- | :--- | :-: | :-: |
| P0 | DL Foundational Concepts | [`DL/DL_Foundational_Concepts.ipynb`](DL/DL_Foundational_Concepts.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/DL_Foundational_Concepts.ipynb) | Legacy TF Err* |
| P0 | DL Training (Optimizers/BN/Dropout) | [`DL/DL_Training_Concepts.ipynb`](DL/DL_Training_Concepts.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/DL_Training_Concepts.ipynb) | Legacy TF Err* |
| P0 | CNN Architectures | [`DL/CNN_Architectures.ipynb`](DL/CNN_Architectures.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/CNN_Architectures.ipynb) | OK |
| P0 | RNN, LSTM & GRU | [`DL/RNN_LSTM_GRU.ipynb`](DL/RNN_LSTM_GRU.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/RNN_LSTM_GRU.ipynb) | Legacy TF Err* |
| P0 | Transformers & Self-Attention | [`DL/Transformers_and_Attention.ipynb`](DL/Transformers_and_Attention.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Transformers_and_Attention.ipynb) | Legacy TF Err* |
| P0 | Transfer Learning & Fine-Tuning | [`DL/TransferLearning_and_FineTuning.ipynb`](DL/TransferLearning_and_FineTuning.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/TransferLearning_and_FineTuning.ipynb) | NEW / OK |
| P1 | Self-Supervised & Contrastive (SimCLR) | [`DL/SelfSupervised_and_ContrastiveLearning.ipynb`](DL/SelfSupervised_and_ContrastiveLearning.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/SelfSupervised_and_ContrastiveLearning.ipynb) | NEW / OK |
| P1 | Diffusion Models (DDPM & DDIM) | [`DL/Diffusion_Models.ipynb`](DL/Diffusion_Models.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Diffusion_Models.ipynb) | NEW / OK |
| P1 | Object Detection & Segmentation (U-Net) | [`DL/ObjectDetection_and_Segmentation.ipynb`](DL/ObjectDetection_and_Segmentation.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/ObjectDetection_and_Segmentation.ipynb) | NEW / OK |
| P1 | DL Explainability (Grad-CAM, IG) | [`DL/Explainability_and_Interpretability_DL.ipynb`](DL/Explainability_and_Interpretability_DL.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Explainability_and_Interpretability_DL.ipynb) | NEW / OK |
| P1 | Model Optimization (Pruning/INT8/KD) | [`DL/ModelOptimization_and_Compression.ipynb`](DL/ModelOptimization_and_Compression.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/ModelOptimization_and_Compression.ipynb) | NEW / OK |
| P1 | Computer Vision | [`DL/Computer_Vision.ipynb`](DL/Computer_Vision.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Computer_Vision.ipynb) | Legacy TF Err* |
| P1 | NLP & Text | [`DL/NLP_and_Text.ipynb`](DL/NLP_and_Text.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/NLP_and_Text.ipynb) | Legacy TF Err* |
| P1 | Generative Models (GAN/VAE) | [`DL/Generative_Models.ipynb`](DL/Generative_Models.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Generative_Models.ipynb) | Legacy TF Err* |
| P2 | Reinforcement Learning | [`DL/Reinforcement_Learning.ipynb`](DL/Reinforcement_Learning.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Reinforcement_Learning.ipynb) | Legacy TF Err* |
| P2 | Time Series DL | [`DL/Time_Series_DL.ipynb`](DL/Time_Series_DL.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Time_Series_DL.ipynb) | Legacy TF Err* |
| P2 | Speech & Audio | [`DL/Speech_and_Audio.ipynb`](DL/Speech_and_Audio.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Speech_and_Audio.ipynb) | Legacy TF Err* |
| P2 | Graph Neural Networks (GNNs) | [`DL/Graph_Neural_Networks.ipynb`](DL/Graph_Neural_Networks.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Graph_Neural_Networks.ipynb) | OK |
| P2 | DL Anomaly Detection | [`DL/Anomaly_Detection_DL.ipynb`](DL/Anomaly_Detection_DL.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/DL/Anomaly_Detection_DL.ipynb) | OK |

*\*The 10 pre-existing TensorFlow notebooks currently have saved errors from the old Windows `dl_env` TensorFlow DLL issue. Run them directly in **Google Colab** (TensorFlow works out-of-the-box there) or port them to PyTorch like the 6 new DL notebooks.*

---

## 3. Artificial Intelligence & Gen-AI (`AI/`) — 10 Notebooks (10/10 Clean)

| Priority | Concept | Notebook | Colab | Status |
| :-: | :--- | :--- | :-: | :-: |
| P0 | LLM Fundamentals, BPE & Scaling Laws | [`AI/LLM_Fundamentals_and_Tokenization.ipynb`](AI/LLM_Fundamentals_and_Tokenization.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/LLM_Fundamentals_and_Tokenization.ipynb) | NEW / OK |
| P0 | Prompt Engineering (CoT, ReAct, ToT) | [`AI/Prompt_Engineering.ipynb`](AI/Prompt_Engineering.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Prompt_Engineering.ipynb) | NEW / OK |
| P0 | Embeddings & Vector Databases (IVF/HNSW) | [`AI/Embeddings_and_VectorDatabases.ipynb`](AI/Embeddings_and_VectorDatabases.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Embeddings_and_VectorDatabases.ipynb) | NEW / OK |
| P0 | RAG (Chunking, Hybrid RRF, Rerank, HyDE) | [`AI/RAG.ipynb`](AI/RAG.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/RAG.ipynb) | REBUILT / OK |
| P1 | Fine-Tuning, LoRA, QLoRA & PEFT | [`AI/FineTuning_LoRA_QLoRA_PEFT.ipynb`](AI/FineTuning_LoRA_QLoRA_PEFT.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/FineTuning_LoRA_QLoRA_PEFT.ipynb) | NEW / OK |
| P1 | Alignment (RLHF/PPO, DPO, GRPO) | [`AI/Alignment_RLHF_DPO.ipynb`](AI/Alignment_RLHF_DPO.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Alignment_RLHF_DPO.ipynb) | NEW / OK |
| P1 | Hallucinations, LLM Evals & Guardrails | [`AI/Hallucinations_Evaluation_and_Guardrails.ipynb`](AI/Hallucinations_Evaluation_and_Guardrails.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Hallucinations_Evaluation_and_Guardrails.ipynb) | NEW / OK |
| P1 | Inference Optimization (KV Cache, vLLM) | [`AI/Inference_Optimization_and_Serving.ipynb`](AI/Inference_Optimization_and_Serving.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Inference_Optimization_and_Serving.ipynb) | NEW / OK |
| P2 | Multimodal AI & VLMs (Mini-CLIP, LLaVA) | [`AI/Multimodal_AI_VLM.ipynb`](AI/Multimodal_AI_VLM.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Multimodal_AI_VLM.ipynb) | NEW / OK |
| P2 | Classical AI Search (A*, Minimax/Alpha-Beta) | [`AI/Classical_AI_Search_and_Planning.ipynb`](AI/Classical_AI_Search_and_Planning.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/AI/Classical_AI_Search_and_Planning.ipynb) | NEW / OK |

---

## 4. Agentic AI (`A-AI/`) — 11 Notebooks (11/11 Clean) + 5 Demo Scripts

| Priority | Concept | Notebook | Colab | Status |
| :-: | :--- | :--- | :-: | :-: |
| P0 | Agent Fundamentals, ReAct & Plan-Execute | [`A-AI/Agent_Fundamentals_and_ReAct.ipynb`](A-AI/Agent_Fundamentals_and_ReAct.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Agent_Fundamentals_and_ReAct.ipynb) | NEW / OK |
| P0 | Tool Calling, JSON Schema & Retries | [`A-AI/Tool_Calling_and_Function_Execution.ipynb`](A-AI/Tool_Calling_and_Function_Execution.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Tool_Calling_and_Function_Execution.ipynb) | NEW / OK |
| P0 | Agent Memory Systems (Short/Long/Hybrid) | [`A-AI/Agent_Memory_Systems.ipynb`](A-AI/Agent_Memory_Systems.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Agent_Memory_Systems.ipynb) | NEW / OK |
| P1 | Multi-Agent Architectures & Topologies | [`A-AI/Multi_Agent_Architectures.ipynb`](A-AI/Multi_Agent_Architectures.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Multi_Agent_Architectures.ipynb) | NEW / OK |
| P1 | Model Context Protocol (MCP / JSON-RPC) | [`A-AI/MCP_Model_Context_Protocol.ipynb`](A-AI/MCP_Model_Context_Protocol.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/MCP_Model_Context_Protocol.ipynb) | NEW / OK |
| P1 | Agentic RAG (CRAG, Self-RAG, Routing) | [`A-AI/Agentic_RAG_and_Workflows.ipynb`](A-AI/Agentic_RAG_and_Workflows.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Agentic_RAG_and_Workflows.ipynb) | NEW / OK |
| P1 | Agent Evals, Observability & Tracing | [`A-AI/Agent_Evals_Observability_and_Tracing.ipynb`](A-AI/Agent_Evals_Observability_and_Tracing.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Agent_Evals_Observability_and_Tracing.ipynb) | NEW / OK |
| P1 | Agent Safety, Guardrails & HITL | [`A-AI/Agent_Safety_Guardrails_and_HITL.ipynb`](A-AI/Agent_Safety_Guardrails_and_HITL.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/Agent_Safety_Guardrails_and_HITL.ipynb) | NEW / OK |
| Demo | Hugging Face Demo | [`A-AI/hugging_face_demo.ipynb`](A-AI/hugging_face_demo.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/hugging_face_demo.ipynb) | Demo |
| Demo | LangChain Demo (requires Ollama) | [`A-AI/langchain_demo.ipynb`](A-AI/langchain_demo.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/langchain_demo.ipynb) | Demo |
| Demo | LangGraph Demo (requires Ollama) | [`A-AI/langgraph_demo.ipynb`](A-AI/langgraph_demo.ipynb) | [Open](https://colab.research.google.com/github/rat-it/MyAI/blob/main/A-AI/langgraph_demo.ipynb) | Demo |

---

## Local vs Google Colab: Which Should You Use?

| Workload | Best Choice | Why |
| :--- | :--- | :--- |
| All 30 ML notebooks | **Local (`AI/ai_env`) or Colab** | Runs in < 20s on CPU, zero extra installs. |
| All 34 new PyTorch/AI/A-AI notebooks | **Local (`AI/ai_env`) or Colab** | 100% offline, deterministic, runs in 5–40s on CPU. |
| The 10 legacy TensorFlow `DL/` notebooks | **Google Colab** | Avoids local Windows TensorFlow DLL issues completely. |
| Scaling DL to CIFAR-10 / ImageNet / real U-Net / Diffusion | **Google Colab (Free T4 GPU)** | 10–30× faster training with 16 GB VRAM. |
| Fine-tuning real 1B–7B LLMs with LoRA / QLoRA | **Google Colab (Free T4 GPU)** | Needs GPU VRAM + fast Hugging Face downloads. |
| Live Ollama / LangChain / LangGraph agents | **Local (`A-AI/.venv`)** | Needs `ollama serve` running locally (or an API key in Colab). |

### Local Environment Quick Reference
- **Recommended unified kernel for ML + PyTorch DL + AI + A-AI concept notebooks:**  
  `C:\AI-Projects\MyAI\AI\ai_env\Scripts\python.exe` (PyTorch `2.11.0+cpu`, scikit-learn `1.7.2`, matplotlib `3.10.8`, pandas, numpy, scipy, seaborn, networkx).
- **Live LangChain/LangGraph/FastAPI/Transformers kernel:**  
  `C:\AI-Projects\MyAI\A-AI\.venv\Scripts\python.exe`.

> **Optional Next Topics (Future Extensions):** Multi-Task & Meta-Learning (MAML), Causal Inference & Uplift Modeling, Online/Bandit Learning, Distributed Training (DDP/FSDP/ZeRO), Long-Context & RoPE/MLA Architectures, Speculative Decoding & FlashAttention Kernels, GraphRAG, and Voice/Realtime Multimodal Agents.

---

## Security & Repo Hygiene Notes
- Before pushing to a public GitHub repo, remove/rotate the commented-out `LANGCHAIN_API_KEY` line in [`A-AI/langsmith_demo.py`](A-AI/langsmith_demo.py) (line 3) and always load secrets from `.env` or environment variables.
- Note that the new notebooks will have working **Open in Colab** links once pushed to `origin/main` on GitHub (`https://github.com/rat-it/MyAI`).
