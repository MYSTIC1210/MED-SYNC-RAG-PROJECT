
# MedSync-Agent: Multimodal RAG for Clinical Evidence Synthesis

A comprehensive Python-based framework for building Retrieval-Augmented Generation (RAG) systems tailored for clinical evidence synthesis and decision support.

## Overview

**MedSync-Agent** is an end-to-end platform that integrates:

- **Multimodal Data Processing**: Handles structured (demographics, lab results) and unstructured (clinical notes, reports) medical data
- **Knowledge Graph Construction**: Builds a multi-relational knowledge graph from clinical entities and relationships
- **Advanced Embeddings**: Generates unified multimodal embeddings combining text, structured data, and temporal information
- **Hybrid Retrieval**: Combines dense vector search with knowledge graph traversal for context-aware retrieval
- **RAG Model Architecture**: Implements transformer-based retrieval-augmented generation for clinical predictions
- **Evidence Synthesis**: Aggregates retrieved evidence into actionable clinical recommendations
- **Explainability**: Provides interpretable predictions with attention mechanisms and evidence tracing

## Project Structure

```
medsync-agent/
 config.py # Configuration and hyperparameters
 data_acquisition.py # Synthetic dataset generation
 data_preprocessing.py # Data cleaning and feature engineering
 knowledge_graph.py # Knowledge graph construction
 embeddings.py # Multimodal embedding generation
 retrieval.py # Retrieval components (dense + KG)
 rag_model.py # RAG model architecture
 training.py # Training pipeline and optimization
 evaluation.py # Evaluation metrics and explainability
 evidence_synthesis.py # Recommendation generation
 main.py # End-to-end orchestration
 requirements.txt # Python dependencies
 README.md # This file
```

## Quick Start

### Installation

1. **Clone repository** (or navigate to project directory)
```bash
cd medsync-agent
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Running the Pipeline

**Basic usage** (default configuration):
```bash
python main.py
```

**With custom parameters**:
```bash
# Generate 1000 patients, train for 50 epochs on GPU
python main.py --patients 1000 --epochs 50 --device cuda

# Run with 5-fold cross-validation
python main.py --cv

# Skip clinical demonstration
python main.py --no-demo

# Specify demo patient
python main.py --demo-patient P00100
```

### Launching the Interactive Dashboard

After running the pipeline, visualize results with the beautiful interactive dashboard:

```bash
# Option 1: Direct streamlit command
streamlit run dashboard.py

# Option 2: Using the launcher script
python run_dashboard.py
```

The dashboard will open at `http://localhost:8501` with:
- **Dashboard Overview**: Key metrics, pipeline execution status, training progress
- ** Knowledge Graph**: Entity distribution, graph statistics, relationship analysis
- **Chart Performance Metrics**: Task-specific performance, ROC curves, clinical validity
- **User Patient Recommendations**: Evidence-based recommendations with confidence levels
- **Settings System Info**: Configuration details, dependencies, runtime statistics

See [DASHBOARD_README.md](DASHBOARD_README.md) for detailed documentation.

## Pipeline Stages

### Stage 1: Data Acquisition & Preprocessing
- Generates realistic synthetic clinical dataset (demographics, labs, notes, imaging)
- Implements missing value imputation and outlier handling
- Performs feature normalization and categorical encoding
- **Output**: Clean, preprocessed clinical data

### Stage 2: Knowledge Graph Construction
- Extracts entities (Patients, Diseases, Medications, Symptoms, Labs)
- Builds semantic relationships (diagnosed_with, prescribed, has_symptom, etc.)
- Computes graph embeddings using random walk-based approach
- **Output**: Multi-relational knowledge graph with embeddings

### Stage 3: Multimodal Embedding Generation
- **Text Embeddings**: Clinical notes biomedical embeddings (384-dim)
- **Structured Embeddings**: Patient features neural embeddings (256-dim)
- **Temporal Embeddings**: Clinical timelines sinusoidal encodings (64-dim)
- **Fusion**: Attention-based multimodal fusion unified representation (640-dim)
- **Output**: Unified patient embeddings capturing all modalities

### Stage 4: Retrieval Component Setup
- **Dense Retrieval**: Vector similarity search over patient embeddings
- **KG Retrieval**: Subgraph traversal and entity similarity search
- **Hybrid Approach**: Combines both with learned weighting and reranking
- **Output**: Configured retriever ready for evidence retrieval

### Stage 5: RAG Model Training
- **Architecture**:
 - Structured encoder: Transforms patient features via transformer
 - Graph encoder: Encodes knowledge graph embeddings
 - Context fusion: Intelligent combination of patient context with retrieved evidence
 - Task heads: Multi-task predictions (recovery, readmission, mortality)
 
- **Training Details**:
 - Loss: Multi-task learning with weighted objectives
 - Optimizer: AdamW with cosine annealing scheduler
 - Regularization: Dropout, weight decay, gradient clipping
 - Early stopping: Patience-based on validation loss

- **Output**: Trained RAG model with learned representations

### Stage 6: Evaluation & Reporting
- **Metrics**: Accuracy, Precision, Recall, F1, AUC-ROC, AUC-PR
- **Clinical Metrics**: Sensitivity, Specificity, Likelihood ratios, PPV/NPV
- **Calibration**: Expected Calibration Error, Brier Score
- **Output**: Comprehensive evaluation report

### Stage 7: Evidence Synthesis & Demo
- Generates clinical recommendations from predictions
- Provides evidence weighting algorithms
- Identifies contraindications and alternative treatments
- Explains predictions using attention mechanisms
- **Output**: Actionable clinical recommendations with confidence metrics

## Configuration

Edit `config.py` to customize:

```python
DEFAULT_CONFIG = MedSyncConfig(
 data=DataConfig(
 n_patients=500,
 normalize_features=True,
 scaling_method="standard",
 ),
 kg=KGConfig(
 entity_embedding_dim=128,
 use_graph_neural_network=True,
 ),
 training=TrainingConfig(
 n_epochs=50,
 batch_size=32,
 learning_rate=1e-4,
 device="cuda",
 ),
 # ... more configs
)
```

## Key Components

### Data Module (`data_acquisition.py`, `data_preprocessing.py`)
- **ClinicalDataGenerator**: Creates realistic synthetic patients
- **ClinicalDataPreprocessor**: Handles cleaning and feature engineering
- **Features**: Demographics, lab tests, clinical notes, imaging, treatments

### Knowledge Graph (`knowledge_graph.py`)
- **ClinicalKnowledgeGraph**: Multi-relational graph with entities and relations
- **Methods**:
 - `build_from_dataframes()`: Construct from clinical data
 - `compute_node_embeddings()`: Generate embeddings
 - `get_patient_subgraph()`: Extract k-hop neighborhoods
 - `retrieve_similar_patients()`: Find similar cases

### Embeddings (`embeddings.py`)
- **TextEmbedder**: Biomedical text embeddings
- **StructuredEmbedder**: Neural network for feature embedding
- **TemporalEmbedder**: Sinusoidal positional encoding
- **MultimodalEmbedder**: Fusion mechanism combining modalities

### Retrieval (`retrieval.py`)
- **DenseRetriever**: Vector similarity search
- **KnowledgeGraphRetriever**: Graph-based context retrieval
- **HybridRetriever**: Combines both approaches
- **ContextAggregator**: Aggregates retrieved evidence

### RAG Model (`rag_model.py`)
- **ClinicalTransformerEncoder**: Patient context encoding
- **ContextFusionModule**: Multi-modal fusion strategies
- **ClinicalRAGModel**: Full RAG architecture
- **ClinicalGenerationModel**: Text generation component
- **CortexRAGSystem**: Complete system orchestration

### Training (`training.py`)
- **ClinicalDataset**: PyTorch dataset wrapper
- **RAGTrainer**: Training loop with early stopping
- **Metrics**: AUC-ROC, F1-score tracking
- **Cross-validation**: K-fold CV support

### Evaluation (`evaluation.py`)
- **ClinicalMetrics**: Comprehensive metric computation
- **AttentionExplainer**: Generate explanations from attention
- **ConfusionMatrixAnalyzer**: Detailed error analysis
- **Reports**: Formatted evaluation summaries

### Evidence Synthesis (`evidence_synthesis.py`)
- **ClinicalEvidenceSynthesizer**: Aggregate evidence recommendations
- **RecommendationFormatter**: Format for clinical display
- **OutcomeTracker**: Validate predictions against outcomes

## Usage Examples

### Training a Model
```python
from main import *
from config import DEFAULT_CONFIG

# Load data
data = load_clinical_dataset(n_patients=500)

# Preprocess
preprocessor = ClinicalDataPreprocessor(DEFAULT_CONFIG)
processed = preprocessor.preprocess_dataset(data)

# Build KG
kg = ClinicalKnowledgeGraph(DEFAULT_CONFIG)
kg.build_from_dataframes(...)

# Train model
model = ClinicalRAGModel(...)
trainer = RAGTrainer(model, device='cuda')
history = trainer.train(train_loader, val_loader, n_epochs=50)
```

### Making Predictions
```python
# Load trained model
model.eval()

with torch.no_grad():
 output = model(structured_features, graph_embeddings, context_embeddings)
 predictions = torch.sigmoid(output['logits'])

# Generate recommendation
synthesizer = ClinicalEvidenceSynthesizer()
recommendation = synthesizer.generate_recommendation(
 patient_data=patient_info,
 predictions=predictions,
 retrieved_evidence=evidence_items
)
```

### Retrieving Evidence
```python
retriever = HybridRetriever(kg)
retriever.add_documents(embeddings, doc_ids)

results = retriever.retrieve(
 query_embedding=patient_embedding,
 entity_context=patient_id,
 top_k=5
)
```

## Expected Results

With default configuration (500 patients, 40 epochs):

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.78-0.85 |
| F1-Score | 0.70-0.78 |
| Sensitivity | 0.75-0.85 |
| Specificity | 0.70-0.80 |
| ECE | 0.08-0.12 |

*Note: Results vary based on random seed and configuration*

## Clinical Validation

### Important Disclaimers
- This system is designed to **SUPPORT** clinical decision-making, not replace physician judgment
- Always obtain proper clinical validation before deployment
- Regulatory approval required for clinical use (FDA, etc.)
- Regular monitoring and retraining needed with new data

### Best Practices
1. **Data Quality**: Ensure comprehensive data collection
2. **Model Validation**: Cross-validate on held-out cohorts
3. **Fairness**: Assess performance across demographic groups
4. **Monitoring**: Track performance metrics in production
5. **Documentation**: Record all model decisions and reasoning
6. **Governance**: Establish clear clinical oversight protocols

## Contributing

To extend MedSync-Agent:

1. **Add new evidence sources**: Extend `data_acquisition.py`
2. **Custom embeddings**: Implement new embedder in `embeddings.py`
3. **Different architectures**: Create new models in `rag_model.py`
4. **New metrics**: Add to `evaluation.py`
5. **Domain extensions**: Build on `evidence_synthesis.py`

## References

### Key Papers
- Karpukhin et al. (2020): "Dense Passage Retrieval for Open-Domain Question Answering"
- Lewis et al. (2020): "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- Devlin et al. (2019): "BERT: Pre-training of Deep Bidirectional Transformers"
- Vaswani et al. (2017): "Attention Is All You Need"

### Clinical ML Resources
- Rajkomar et al. (2018): "Scalable Machine Learning for Acute Care"
- Chen et al. (2019): "Deep Learning for Healthcare"
- FDA Software Validation Guidelines

## Support

For issues, questions, or contributions:

1. Check documentation and code comments
2. Review example usage in main.py
3. Consult config.py for parameter tuning
4. Check evaluation reports for inference issues

## License

This project is provided for educational and research purposes.

## Acknowledgments

Built with modern ML libraries: PyTorch, Transformers, scikit-learn, NetworkX

---

**Happy healing with AI! **
