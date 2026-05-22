"""
dashboard.py
============
Streamlit dashboard for MedSync pipeline visualization and analysis.

Displays:
- Pipeline execution status and metrics
- Knowledge graph statistics and visualization
- Model performance metrics
- Clinical recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import time
from typing import Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("dashboard")

# Project imports
from data_processing import load_and_preprocess
from knowledge_graph import ClinicalKnowledgeGraph
from rag_model import ClinicalRAGModel, ClinicalRetriever, CortexRAGSystem
from training import (
    ClinicalDataset,
    RAGTrainer,
    prepare_training_data,
    run_cross_validation,
)
from evaluation import generate_evaluation_report, AttentionExplainer
import torch
from sklearn.model_selection import train_test_split

# =====================================================================
# Page Configuration
# =====================================================================
st.set_page_config(
    page_title="MedSync Dashboard",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        margin: 10px 0;
    }
    .metric-label {
        font-size: 14px;
        opacity: 0.9;
    }
    </style>
    """, unsafe_allow_html=True)

# =====================================================================
# Sidebar Configuration
# =====================================================================
st.sidebar.title("Configuration")

# Dataset and Training
st.sidebar.subheader("Dataset & Training")
n_patients = st.sidebar.slider("Number of Patients", 10, 500, 50, step=10)
n_epochs = st.sidebar.slider("Training Epochs", 1, 100, 10, step=1)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model Architecture
st.sidebar.subheader("Model Architecture")
latent_dim = st.sidebar.slider("Latent Dimension", 64, 512, 128, step=64)
hidden_dim = st.sidebar.slider("Hidden Dimension", 128, 1024, 256, step=128)
n_heads = st.sidebar.slider("Attention Heads", 2, 16, 4, step=2)
dropout = st.sidebar.slider("Dropout Rate", 0.1, 0.7, 0.35, step=0.05)

# Regularization
st.sidebar.subheader("Regularization")
weight_decay = st.sidebar.selectbox("L2 Regularization (weight_decay)", [1e-4, 1e-3, 1e-2], index=1)
l1_penalty = st.sidebar.selectbox("L1 Penalty", [1e-6, 1e-5, 1e-4, 1e-3], index=1)

# Data Augmentation & Optimization
st.sidebar.subheader("Optimization")
mixup_alpha = st.sidebar.slider("Mixup Strength (alpha)", 0.0, 0.5, 0.2, step=0.05)
ensemble_size = st.sidebar.radio("Ensemble Size", [1, 2, 3, 5], index=2)
task_weights_preset = st.sidebar.selectbox("Task Weights", 
    ["Balanced [1.0, 1.0, 1.0]", "Optimized [1.0, 1.8, 2.5]", "Mortality Focus [1.0, 1.5, 3.0]"],
    index=1)

# Learning Rate
learning_rate = st.sidebar.selectbox("Learning Rate", [1e-4, 2.5e-4, 5e-4, 1e-3], index=1)

# Map task weights preset to values
task_weights_map = {
    "Balanced [1.0, 1.0, 1.0]": [1.0, 1.0, 1.0],
    "Optimized [1.0, 1.8, 2.5]": [1.0, 1.8, 2.5],
    "Mortality Focus [1.0, 1.5, 3.0]": [1.0, 1.5, 3.0],
}
task_weights = task_weights_map[task_weights_preset]

# Page selection
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Knowledge Graph", "Performance Metrics", "Clinical Demo"]
)

st.sidebar.markdown("---")
st.sidebar.info("MedSync: Intelligent Clinical Decision Support System")

# =====================================================================
# Cache for pipeline execution
# =====================================================================
@st.cache_resource
def run_pipeline(n_patients_val, n_epochs_val, _dropout, _hidden_dim, _latent_dim, 
                 _n_heads, _weight_decay, _l1_penalty, _mixup_alpha, 
                 _ensemble_size, _learning_rate, _task_weights):
    """Run the complete MedSync pipeline."""
    with st.spinner("Running pipeline..."):
        t0 = time.time()
        
        # Step 1: Data
        st.status("Loading data...", state="running")
        data = load_and_preprocess(n_patients=n_patients_val)
        
        # Step 2: Knowledge Graph
        st.status("Building knowledge graph...", state="running")
        kg = ClinicalKnowledgeGraph()
        kg.build_from_dataframes(
            data["demographics"],
            data["labs"],
            data["notes"],
            data["imaging"],
        )
        emb_matrix, emb_map = kg.compute_node_embeddings(dim=64)
        
        # Step 3: Prepare Data
        st.status("Preparing training data...", state="running")
        patient_ids = data["demographics"]["patient_id"].tolist()
        graph_embeddings_map = {}
        for pid in patient_ids:
            subgraph = kg.get_patient_subgraph(pid, hops=1)
            neighbor_embs = [emb_map[n] for n in subgraph.nodes() if n in emb_map]
            graph_embeddings_map[pid] = (
                np.mean(neighbor_embs, axis=0) if neighbor_embs else np.zeros(64)
            )
        
        context_embeddings_map = {}
        for pid in patient_ids:
            similar = kg.retrieve_similar_patients(pid, top_k=3)
            ctx_list = [graph_embeddings_map.get(spid, np.zeros(64)) for spid, _ in similar]
            while len(ctx_list) < 3:
                ctx_list.append(np.zeros(64))
            padded = np.stack(ctx_list[:3])
            padding = np.zeros((3, 128 - 64))
            context_embeddings_map[pid] = np.concatenate([padded, padding], axis=1)
        
        X_struct, X_graph, X_ctx, y, aligned_ids = prepare_training_data(
            patient_features=data["patient_features"],
            outcomes=data["outcomes"],
            graph_embeddings_map=graph_embeddings_map,
            context_embeddings_map=context_embeddings_map,
            top_k=3,
            latent_dim=128,
            graph_emb_dim=64,
        )
        
        # Step 4: Train
        st.status("Training model...", state="running")
        idx = np.arange(len(y))
        tr_idx, va_idx = train_test_split(idx, test_size=0.2, stratify=y[:, 0].astype(int), random_state=42)
        
        X_struct_tr, X_struct_va = X_struct[tr_idx], X_struct[va_idx]
        X_graph_tr, X_graph_va = X_graph[tr_idx], X_graph[va_idx]
        X_ctx_tr, X_ctx_va = X_ctx[tr_idx], X_ctx[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        
        train_dataset = ClinicalDataset(X_struct_tr, X_graph_tr, X_ctx_tr, y_tr)
        val_dataset = ClinicalDataset(X_struct_va, X_graph_va, X_ctx_va, y_va)
        
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32)
        
        model = ClinicalRAGModel(
            structured_dim=X_struct.shape[1],
            graph_emb_dim=64,
            latent_dim=_latent_dim,
            hidden_dim=_hidden_dim,
            n_heads=_n_heads,
            n_tasks=y.shape[1],
            dropout=_dropout,
        )
        model = model.to(device)
        
        trainer = RAGTrainer(
            model, 
            device=device, 
            lr=_learning_rate,
            weight_decay=_weight_decay,
            l1_penalty=_l1_penalty,
            task_weights=_task_weights,
            mixup_alpha=_mixup_alpha
        )
        trainer.train(train_loader, val_loader, n_epochs=n_epochs_val)
        
        # Train ensemble if needed
        ensemble_models = [model]
        if _ensemble_size > 1:
            for i in range(1, _ensemble_size):
                st.status(f"Training ensemble model {i+1}/{_ensemble_size}...", state="running")
                ens_model = ClinicalRAGModel(
                    structured_dim=X_struct.shape[1],
                    graph_emb_dim=64,
                    latent_dim=_latent_dim,
                    hidden_dim=_hidden_dim,
                    n_heads=_n_heads,
                    n_tasks=y.shape[1],
                    dropout=_dropout,
                )
                ens_model = ens_model.to(device)
                ens_trainer = RAGTrainer(
                    ens_model,
                    device=device,
                    lr=_learning_rate,
                    weight_decay=_weight_decay,
                    l1_penalty=_l1_penalty,
                    task_weights=_task_weights,
                    mixup_alpha=_mixup_alpha
                )
                ens_trainer.train(train_loader, val_loader, n_epochs=n_epochs_val)
                ensemble_models.append(ens_model)
        
        elapsed = time.time() - t0
        st.status("Pipeline complete!", state="complete")
        
        return {
            'data': data,
            'kg': kg,
            'emb_map': emb_map,
            'model': model,
            'ensemble_models': ensemble_models,
            'trainer': trainer,
            'va_idx': va_idx,
            'aligned_ids': aligned_ids,
            'X_struct': X_struct,
            'X_graph': X_graph,
            'X_ctx': X_ctx,
            'y': y,
            'history': trainer.history,
            'graph_embeddings_map': graph_embeddings_map,
            'context_embeddings_map': context_embeddings_map,
            'elapsed': elapsed,
            'config': {
                'n_patients': n_patients_val,
                'n_epochs': n_epochs_val,
                'dropout': _dropout,
                'hidden_dim': _hidden_dim,
                'latent_dim': _latent_dim,
                'n_heads': _n_heads,
                'weight_decay': _weight_decay,
                'l1_penalty': _l1_penalty,
                'mixup_alpha': _mixup_alpha,
                'ensemble_size': _ensemble_size,
                'learning_rate': _learning_rate,
                'task_weights': _task_weights,
            }
        }

# =====================================================================
# Execute Pipeline
# =====================================================================
pipeline_results = run_pipeline(
    n_patients, n_epochs, dropout, hidden_dim, latent_dim, n_heads,
    weight_decay, l1_penalty, mixup_alpha, ensemble_size, learning_rate, task_weights
)

# =====================================================================
# PAGE 1: Overview
# =====================================================================
if page == "🏠 Overview":
    st.title("🏥 MedSync Pipeline Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("👥 Patients", int(len(pipeline_results['data']['demographics'])))
    
    with col2:
        kg_stats = pipeline_results['kg'].get_stats()
        st.metric("📊 KG Nodes", int(kg_stats['total_nodes']))
    
    with col3:
        st.metric("🔗 KG Edges", int(kg_stats['total_edges']))
    
    with col4:
        st.metric("⏱️ Execution Time", f"{pipeline_results['elapsed']:.1f}s")
    
    st.markdown("---")
    
    # Pipeline Status
    st.subheader("Pipeline Stages")
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("Data Acquisition & Preprocessing")
        st.info("Knowledge Graph Construction")
        st.info("Model Training")
        st.info("Evaluation")
    
    with col2:
        st.success(f"{len(pipeline_results['data']['labs'])} Lab Records")
        st.success(f"{len(pipeline_results['data']['notes'])} Clinical Notes")
        st.success(f"{len(pipeline_results['data']['imaging'])} Imaging Samples")
        st.success(f"{pipeline_results['y'].shape[1]} Clinical Tasks")
    
    st.markdown("---")
    
    # Model Configuration Display
    st.subheader("Model Configuration")
    config = pipeline_results.get('config', {})
    
    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
    
    with cfg_col1:
        st.write("**Architecture**")
        st.write(f"- Latent Dim: {config.get('latent_dim', 128)}")
        st.write(f"- Hidden Dim: {config.get('hidden_dim', 256)}")
        st.write(f"- Attention Heads: {config.get('n_heads', 4)}")
        st.write(f"- Dropout: {config.get('dropout', 0.35):.2f}")
    
    with cfg_col2:
        st.write("**Regularization**")
        st.write(f"- Weight Decay (L2): {config.get('weight_decay', 1e-3):.0e}")
        st.write(f"- L1 Penalty: {config.get('l1_penalty', 1e-5):.0e}")
        st.write(f"- Mixup Alpha: {config.get('mixup_alpha', 0.2):.2f}")
        st.write(f"- Ensemble Size: {config.get('ensemble_size', 1)}")
    
    with cfg_col3:
        st.write("**Training**")
        st.write(f"- Learning Rate: {config.get('learning_rate', 2.5e-4):.0e}")
        st.write(f"- Task Weights: {config.get('task_weights', [1.0, 1.5, 2.0])}")
        st.write(f"- Epochs: {config.get('n_epochs', 10)}")
        st.write(f"- Patients: {config.get('n_patients', 50)}")
    
    st.markdown("---")
    st.subheader("Training Progress")
    
    if pipeline_results['history']:
        history_df = pd.DataFrame(pipeline_results['history'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=history_df['train_loss'],
                mode='lines',
                name='Train Loss',
                line=dict(color='#667eea')
            ))
            fig.add_trace(go.Scatter(
                y=history_df['val_loss'],
                mode='lines',
                name='Val Loss',
                line=dict(color='#f093fb')
            ))
            fig.update_layout(
                title="Loss Curves",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                height=400,
                hovermode='x unified'
            )
            st.plotly_chart(fig, width='stretch')
        
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=history_df['train_auc'],
                mode='lines',
                name='Train AUC',
                line=dict(color='#11998e')
            ))
            fig.add_trace(go.Scatter(
                y=history_df['val_auc'],
                mode='lines',
                name='Val AUC',
                line=dict(color='#38ef7d')
            ))
            fig.update_layout(
                title="AUC Evolution",
                xaxis_title="Epoch",
                yaxis_title="AUC",
                height=400,
                hovermode='x unified'
            )
            st.plotly_chart(fig, width='stretch')

# =====================================================================
# PAGE 2: Knowledge Graph
# =====================================================================
elif page == "📊 Knowledge Graph":
    st.title("Knowledge Graph Analysis")
    
    kg_stats = pipeline_results['kg'].get_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Nodes", kg_stats['total_nodes'])
    with col2:
        st.metric("Total Edges", kg_stats['total_edges'])
    with col3:
        avg_degree = (kg_stats['total_edges'] * 2) / kg_stats['total_nodes'] if kg_stats['total_nodes'] > 0 else 0
        st.metric("Avg Node Degree", f"{avg_degree:.2f}")
    with col4:
        st.metric("Node Types", len(kg_stats['node_types']))
    
    st.markdown("---")
    
    # Node Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Node Type Distribution")
        node_types = kg_stats['node_types']
        if node_types:
            fig = go.Figure(data=[go.Pie(
                labels=list(node_types.keys()),
                values=list(node_types.values()),
                marker=dict(colors=['#667eea', '#764ba2', '#f093fb', '#4facfe', '#00f2fe'])
            )])
            fig.update_layout(height=400)
            st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Edge Type Distribution")
        edge_types = kg_stats['edge_types']
        if edge_types:
            fig = go.Figure(data=[go.Bar(
                x=list(edge_types.keys()),
                y=list(edge_types.values()),
                marker=dict(color=['#667eea', '#764ba2', '#f093fb', '#4facfe', '#00f2fe', '#43e97b', '#fa709a'])
            )])
            fig.update_layout(
                title="",
                xaxis_title="Edge Type",
                yaxis_title="Count",
                height=400,
                xaxis_tickangle=-45
            )
            st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    st.subheader("Node Type Details")
    node_details = pd.DataFrame([
        {"Type": k, "Count": v, "Percentage": f"{v/kg_stats['total_nodes']*100:.1f}%"}
        for k, v in kg_stats['node_types'].items()
    ])
    st.dataframe(node_details, width='stretch')

# =====================================================================
# PAGE 3: Performance Metrics
# =====================================================================
elif page == "📈 Performance Metrics":
    st.title("Model Performance Metrics")
    
    # Evaluate model
    with st.spinner("Evaluating model..."):
        X_struct = pipeline_results['X_struct']
        X_graph = pipeline_results['X_graph']
        X_ctx = pipeline_results['X_ctx']
        y = pipeline_results['y']
        va_idx = pipeline_results['va_idx']
        ensemble_models = pipeline_results.get('ensemble_models', [pipeline_results['model']])
        trainer = pipeline_results['trainer']
        
        # Validation predictions
        X_struct_va = torch.tensor(X_struct[va_idx], dtype=torch.float32).to(trainer.device)
        X_graph_va = torch.tensor(X_graph[va_idx], dtype=torch.float32).to(trainer.device)
        X_ctx_va = torch.tensor(X_ctx[va_idx], dtype=torch.float32).to(trainer.device)
        y_va = y[va_idx]
        
        # Ensemble predictions
        ensemble_probs = None
        with torch.no_grad():
            for model in ensemble_models:
                output = model(X_struct_va, X_graph_va, X_ctx_va)
                model_probs = torch.sigmoid(output['logits']).cpu().numpy()
                if ensemble_probs is None:
                    ensemble_probs = model_probs / len(ensemble_models)
                else:
                    ensemble_probs += model_probs / len(ensemble_models)
        
        probs = ensemble_probs  # Use ensemble average as primary predictions
        
        task_names = ["Readmission 30d", "Adverse Event 90d", "Mortality 1yr"]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            task_idx = 0
            from sklearn.metrics import roc_auc_score, auc, precision_recall_curve, accuracy_score, f1_score
            auroc = roc_auc_score(y_va[:, task_idx], probs[:, task_idx])
            st.metric(task_names[task_idx], f"{auroc:.3f}", delta=f"+{auroc-0.5:.3f}")
        
        with col2:
            task_idx = 1
            auroc = roc_auc_score(y_va[:, task_idx], probs[:, task_idx])
            st.metric(task_names[task_idx], f"{auroc:.3f}", delta=f"+{auroc-0.5:.3f}")
        
        with col3:
            task_idx = 2
            auroc = roc_auc_score(y_va[:, task_idx], probs[:, task_idx])
            st.metric(task_names[task_idx], f"{auroc:.3f}", delta=f"+{auroc-0.5:.3f}")
        
        st.markdown("---")
        
        # Ensemble Info
        if len(ensemble_models) > 1:
            st.info(f"Ensemble Mode Enabled: Predictions averaged from {len(ensemble_models)} models for improved robustness")
        
        # ROC Curves
        st.subheader("ROC Curves")
        from sklearn.metrics import roc_curve
        
        col1, col2, col3 = st.columns(3)
        
        for col_idx, col in enumerate([col1, col2, col3]):
            with col:
                fpr, tpr, _ = roc_curve(y_va[:, col_idx], probs[:, col_idx])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC', line=dict(color='#667eea')))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(color='gray', dash='dash')))
                fig.update_layout(
                    title=task_names[col_idx],
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    height=350,
                )
                st.plotly_chart(fig, width='stretch')

# =====================================================================
# PAGE 4: Clinical Demo
# =====================================================================
elif page == "🔍 Clinical Demo":
    st.title("🔍 Clinical Decision Support Demo")
    
    # Patient selection
    patient_ids = pipeline_results['aligned_ids']
    selected_patient = st.selectbox("Select Patient", patient_ids[:20])
    
    if selected_patient:
        with st.spinner("Generating clinical recommendations..."):
            # Get patient data
            pid_idx = patient_ids.index(selected_patient)
            trainer = pipeline_results['trainer']
            X_struct_s = torch.tensor(pipeline_results['X_struct'][pid_idx:pid_idx+1], dtype=torch.float32).to(trainer.device)
            X_graph_s = torch.tensor(pipeline_results['X_graph'][pid_idx:pid_idx+1], dtype=torch.float32).to(trainer.device)
            X_ctx_s = torch.tensor(pipeline_results['X_ctx'][pid_idx:pid_idx+1], dtype=torch.float32).to(trainer.device)
            
            model = pipeline_results['model']
            trainer = pipeline_results['trainer']
            
            with torch.no_grad():
                output = model(X_struct_s, X_graph_s, X_ctx_s)
                probs = torch.sigmoid(output['logits']).cpu().numpy()[0]
            
            # Display predictions
            col1, col2, col3, col4 = st.columns(4)
            
            composite_risk = np.mean(probs) * 100
            with col1:
                st.metric("Composite Risk", f"{composite_risk:.1f}%")
            
            with col2:
                st.metric("Readmission 30d", f"{probs[0]*100:.1f}%")
            
            with col3:
                st.metric("Adverse Event 90d", f"{probs[1]*100:.1f}%")
            
            with col4:
                st.metric("Mortality 1yr", f"{probs[2]*100:.1f}%")
            
            st.markdown("---")
            
            # Clinical Recommendations
            st.subheader("📋 Clinical Recommendations")
            
            if composite_risk < 25:
                st.success("[LOW RISK] Routine follow-up appropriate.")
                st.info("• Continue current care plan\n• Routine follow-up in 3 months\n• Reinforce lifestyle counseling")
            elif composite_risk < 50:
                st.warning("⚠️ [MODERATE RISK] Enhanced monitoring recommended.")
                st.info("• Increase monitoring frequency\n• Consider preventive interventions\n• Follow-up in 4-6 weeks")
            else:
                st.error("🔴 [HIGH RISK] Intensive management needed.")
                st.info("• Urgent clinical review required\n• Intensive monitoring and intervention\n• Follow-up within 1 week\n• Consider specialist consultation")
            
            st.markdown("---")
            
            # Risk Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=composite_risk,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Composite Risk Score"},
                delta={'reference': 50},
                gauge={'axis': {'range': [None, 100]},
                       'bar': {'color': "darkblue"},
                       'steps': [
                           {'range': [0, 25], 'color': "lightgray"},
                           {'range': [25, 50], 'color': "yellow"},
                           {'range': [50, 100], 'color': "red"}],
                       'threshold': {'line': {'color': "red", 'width': 4},
                                     'thickness': 0.75,
                                     'value': 50}}
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, width='stretch')
            
            # Evidence basis
            st.subheader("🔍 Evidence Basis (Retrieved Context)")
            kg = pipeline_results['kg']
            subgraph = kg.get_patient_subgraph(selected_patient, hops=2)
            st.info(f"Patient subgraph: {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges")
            
            # Similar patients
            similar = kg.retrieve_similar_patients(selected_patient, top_k=3)
            if similar:
                st.subheader("👥 Similar Patient Profiles")
                for i, (sim_pid, score) in enumerate(similar[:3], 1):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"{i}. Patient {sim_pid}")
                    with col2:
                        st.write(f"Sim: {score:.3f}")
