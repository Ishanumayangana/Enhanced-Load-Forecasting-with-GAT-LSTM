# Enhanced Load Forecasting with GAT-LSTM Model

This project implements a state-of-the-art hybrid deep learning model combining **Graph Attention Networks (GAT)** and **Long Short-Term Memory (LSTM)** networks for electricity load forecasting. The model is designed to handle the spatial and temporal dependencies inherent in load forecasting, making it more accurate and robust than traditional methods.

## 🎯 Project Overview

Load forecasting is crucial for efficient power system operation, energy management, and grid stability. This implementation:
- Uses **GAT with multi-head attention** to model spatial relationships between different nodes (substations, regions)
- Employs **LSTM** to capture temporal dependencies and sequential patterns in load data
- Combines both spatial and temporal attention mechanisms for superior forecasting accuracy
- Provides comprehensive visualizations and performance analysis
- Includes complete training pipeline with early stopping and learning rate scheduling

## 🏗️ Model Architecture

```
Input: Historical Load Sequences (batch_size, seq_length, num_nodes, features)
    ↓
┌─────────────────────────────────────────────────────────┐
│          SPATIAL ATTENTION MODULE (GAT)                 │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Multi-Head Graph Attention Layers              │   │
│  │  - Attention Heads: 2-4                         │   │
│  │  - Graph Structure: Correlation-based           │   │
│  │  - Edge Weights: Dynamic                        │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
    ↓ (batch_size, seq_length, num_nodes, spatial_features)
┌─────────────────────────────────────────────────────────┐
│         TEMPORAL ATTENTION MODULE (LSTM)                │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Multi-Layer LSTM                               │   │
│  │  - Bidirectional: Optional                      │   │
│  │  - Dropout Regularization                       │   │
│  │  - Sequence Processing                          │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
    ↓ (batch_size, temporal_features)
┌─────────────────────────────────────────────────────────┐
│           FULLY CONNECTED LAYERS                        │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Dense → ReLU → Dropout → Dense                 │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
    ↓
Output: Load Predictions (batch_size, num_nodes)
```

### Key Components:

1. **Graph Attention Network (GAT)**
   - **Multi-head attention**: 2-4 parallel attention mechanisms for diverse feature learning
   - **Node feature aggregation**: Weighted combination of neighbor features
   - **ELU activation**: Smooth non-linearity for better gradients
   - **Dropout regularization**: Prevents overfitting (0.3 rate)

2. **LSTM Network**
   - **Sequential processing**: Captures temporal dependencies across time steps
   - **Hidden state**: Maintains context information (64-128 dimensions)
   - **Multi-layer stacking**: 1-2 layers for hierarchical feature learning
   - **Optional bidirectional**: Forward and backward temporal processing

3. **Graph Construction**
   - **Correlation-based edges**: Automatic graph structure from data correlations
   - **Threshold filtering**: Edge threshold of 0.6 for meaningful connections
   - **Dynamic edge weights**: Based on absolute correlation values
   - **Fully connected option**: Dense graph for strong spatial dependencies

## 📁 Project Structure

```
Sample GAT with LSTM creating/
│
├── GAT_LSTM_Load_Forecasting.ipynb   # Main implementation notebook
│   ├── Section 1: Introduction & Setup
│   ├── Section 2: Configuration & Hyperparameters
│   ├── Section 3: Data Generation
│   ├── Section 4: Exploratory Data Analysis
│   ├── Section 5: Data Preprocessing
│   ├── Section 6: Graph Construction
│   ├── Section 7: GAT Model Implementation
│   ├── Section 8: LSTM Model Implementation
│   ├── Section 9: Hybrid GAT-LSTM Model
│   ├── Section 10: Training Setup
│   ├── Section 11: Model Training
│   ├── Section 12: Training History Visualization
│   ├── Section 13: Model Evaluation
│   ├── Section 14: Predictions Visualization
│   ├── Section 15: Performance Analysis
│   ├── Section 16: Model Export & Saving
│   └── Section 17: Conclusion & Future Work
│
└── Generated Directories (created automatically):
    ├── data/                 # Generated synthetic data
    ├── models/               # Saved model checkpoints
    ├── results/              # Performance metrics & reports
    └── plots/                # Visualization outputs
```

### 📓 Notebook Structure

The **GAT_LSTM_Load_Forecasting.ipynb** notebook is self-contained and includes:
- ✅ Complete code implementation
- ✅ Detailed documentation and explanations
- ✅ Interactive visualizations
- ✅ Step-by-step execution
- ✅ Professional markdown formatting
- ✅ Comprehensive comments

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+** (3.9 or 3.10 recommended)
- **Jupyter Notebook** or **JupyterLab** or **VS Code** with Jupyter extension
- **CPU** is sufficient (GPU optional for faster training)
- **8GB RAM** minimum (16GB recommended)


**Required packages:**
```
torch>=2.0.0
torch-geometric>=2.3.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
tqdm>=4.65.0
scipy>=1.10.0
```

```python
class Config:
    # Data parameters (Optimized for CPU)
    NUM_NODES = 10              # Number of spatial nodes
    SEQUENCE_LENGTH = 12        # Historical time steps
    FORECAST_HORIZON = 1        # Prediction steps ahead
    
    # GAT parameters
    GAT_HIDDEN_DIM = 32         # Hidden dimension
    GAT_NUM_HEADS = 2           # Attention heads
    GAT_NUM_LAYERS = 1          # Number of GAT layers
    GAT_DROPOUT = 0.3           # Dropout rate
    
    # LSTM parameters  
    LSTM_HIDDEN_DIM = 64        # Hidden dimension
    LSTM_NUM_LAYERS = 1         # Number of LSTM layers
    LSTM_DROPOUT = 0.2          # Dropout rate
    
    # Training parameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 20             # Reduced for faster demo
    PATIENCE = 10               # Early stopping
```

**Note:** Current configuration is optimized for **CPU training**. For GPU training with larger datasets, increase these values.

## 📊 Model Configuration Details

### Default Configuration (CPU-Optimized)

| Component | Parameter | Value | Description |
|-----------|-----------|-------|-------------|
| **Data** | NUM_NODES | 10 | Spatial locations/nodes |
| | SEQUENCE_LENGTH | 12 | Historical time steps |
| | FORECAST_HORIZON | 1 | Steps ahead to predict |
| | EDGE_THRESHOLD | 0.6 | Correlation threshold for edges |
| **GAT** | GAT_HIDDEN_DIM | 32 | Hidden layer dimension |
| | GAT_NUM_HEADS | 2 | Number of attention heads |
| | GAT_NUM_LAYERS | 1 | Number of GAT layers |
| | GAT_DROPOUT | 0.3 | Dropout rate |
| **LSTM** | LSTM_HIDDEN_DIM | 64 | Hidden state dimension |
| | LSTM_NUM_LAYERS | 1 | Number of LSTM layers |
| | LSTM_DROPOUT | 0.2 | Dropout rate |
| **Training** | BATCH_SIZE | 32 | Batch size |
| | LEARNING_RATE | 0.001 | Initial learning rate |
| | NUM_EPOCHS | 20 | Maximum epochs |
| | PATIENCE | 10 | Early stopping patience |

### For Production/GPU Training

Increase these values for better performance:
- NUM_NODES: 20-50
- SEQUENCE_LENGTH: 24-168 (hours to weeks)
- GAT_HIDDEN_DIM: 64-128
- GAT_NUM_HEADS: 4-8
- GAT_NUM_LAYERS: 2-3
- LSTM_HIDDEN_DIM: 128-256
- LSTM_NUM_LAYERS: 2-3
- NUM_EPOCHS: 100-200

## 📈 Results & Outputs

The notebook generates comprehensive outputs:

### 1. **Training Visualizations**
- **Loss curves**: Training and validation loss over epochs
- **MAE progression**: Mean Absolute Error tracking
- **RMSE progression**: Root Mean Squared Error tracking
- **Learning rate schedule**: Adaptive learning rate changes

### 2. **Prediction Analysis**
- **Time series plots**: Actual vs Predicted values for selected nodes
- **Scatter plots**: Predicted vs Actual with perfect prediction line
- **Residual plots**: Error distribution analysis
- **Error histograms**: Statistical error distribution

### 3. **Performance Metrics**
Comprehensive evaluation includes:
- **MSE** (Mean Squared Error): Overall prediction accuracy
- **RMSE** (Root Mean Squared Error): Error in original units
- **MAE** (Mean Absolute Error): Average prediction deviation
- **R² Score**: Coefficient of determination (0-1, higher is better)
- **MAPE** (Mean Absolute Percentage Error): Percentage-wise accuracy
- **Per-node metrics**: Individual performance for each spatial location

### 4. **Generated Files**

**Plots/** (automatic):
- `eda_load_patterns.png` - Exploratory data analysis
- `correlation_matrix.png` - Node correlation heatmap
- `graph_structure.png` - Adjacency matrix and degree distribution
- `training_history.png` - Training metrics over time
- `predictions_vs_actual.png` - Prediction comparison
- `scatter_residuals.png` - Scatter and residual plots
- `error_distribution.png` - Error analysis
- `performance_analysis.png` - Comprehensive performance summary

**Results/**:
- `training_history.json` - Training metrics data
- `test_results.json` - Final evaluation metrics
- `node_metrics.csv` - Per-node performance data
- `model_report_[timestamp].md` - Comprehensive report

**Models/**:
- `gat_lstm_final_[timestamp].pt` - Trained model checkpoint
- `scaler_[timestamp].pkl` - Data normalization scaler

### Expected Performance (on synthetic data)

With default configuration:
- **Training Time**: ~10-20 minutes on CPU
- **R² Score**: 0.85 - 0.95
- **MAE**: 15 - 30 kW (denormalized)
- **RMSE**: 20 - 40 kW (denormalized)
- **MAPE**: 2% - 8%

**Note**: Actual performance depends on data characteristics and configuration.

## 🔬 Technical Features

### Advanced Spatial Modeling (GAT)
- ✅ **Multi-head attention mechanism**: Parallel attention for diverse pattern learning
- ✅ **Dynamic edge weights**: Correlation-based graph construction
- ✅ **Node feature aggregation**: Weighted neighbor information
- ✅ **ELU activation**: Smooth non-linearity for gradient flow
- ✅ **Layer normalization**: Stable training dynamics
- ✅ **Dropout regularization**: Prevents overfitting

### Sophisticated Temporal Modeling (LSTM)
- ✅ **Sequential processing**: Captures time dependencies
- ✅ **Hidden state memory**: Long-term pattern retention
- ✅ **Multi-layer stacking**: Hierarchical feature learning
- ✅ **Gradient clipping**: Prevents exploding gradients
- ✅ **Dropout between layers**: Regularization
- ✅ **Optional bidirectional**: Forward and backward processing

### Robust Data Processing
- ✅ **StandardScaler normalization**: Zero mean, unit variance
- ✅ **Sliding window sequences**: Overlapping time windows
- ✅ **Train/Val/Test splits**: 70/15/15 ratio
- ✅ **Automatic graph construction**: From correlation matrix
- ✅ **Edge filtering**: Threshold-based meaningful connections

### Advanced Training Features
- ✅ **Early stopping**: Prevents overfitting
- ✅ **Learning rate scheduling**: ReduceLROnPlateau
- ✅ **Gradient clipping**: Stability during training
- ✅ **Combined loss function**: MSE + MAE weighted
- ✅ **Progress tracking**: Real-time metrics with tqdm
- ✅ **Model checkpointing**: Save best model

### Comprehensive Evaluation
- ✅ **Multiple metrics**: MSE, RMSE, MAE, R², MAPE
- ✅ **Per-node analysis**: Individual location performance
- ✅ **Residual analysis**: Error pattern detection
- ✅ **Statistical summaries**: Mean, std, min, max
- ✅ **Visual comparisons**: Multiple plot types
- ✅ **Export capabilities**: JSON, CSV, Markdown reports


### Adjusting Model Complexity

**For larger datasets (GPU recommended):**
```python
config.NUM_NODES = 50
config.SEQUENCE_LENGTH = 24
config.GAT_HIDDEN_DIM = 128
config.GAT_NUM_HEADS = 4
config.GAT_NUM_LAYERS = 2
config.LSTM_HIDDEN_DIM = 256
config.LSTM_NUM_LAYERS = 2
config.NUM_EPOCHS = 100
```

**For faster training (CPU):**
```python
config.NUM_NODES = 5
config.SEQUENCE_LENGTH = 6
config.GAT_HIDDEN_DIM = 16
config.GAT_NUM_HEADS = 2
config.GAT_NUM_LAYERS = 1
config.LSTM_HIDDEN_DIM = 32
config.LSTM_NUM_LAYERS = 1
config.NUM_EPOCHS = 10
```

### Adding External Features

Extend the model to include weather, calendar, or other features:

```python
# Modify INPUT_DIM in config
config.INPUT_DIM = 5  # e.g., load + temp + humidity + day_of_week + hour

# Prepare multi-feature input
X_train = np.stack([
    load_sequences,
    temperature_sequences,
    humidity_sequences,
    dow_sequences,
    hour_sequences
], axis=-1)
```

### Custom Graph Structure

Modify graph construction logic:

```python
# Distance-based graph instead of correlation
def build_distance_graph(node_coordinates, threshold_km):
    # Calculate pairwise distances
    # Create edges for nodes within threshold
    pass

# Use predefined adjacency matrix
adj_matrix = np.load('custom_adjacency.npy')
edge_index, edge_attr = adjacency_to_edge_index(adj_matrix)
```

### Multi-Horizon Forecasting

Predict multiple steps ahead:

```python
config.FORECAST_HORIZON = 24  # Predict next 24 hours

# Modify model output layer
self.fc_layers = nn.Sequential(
    nn.Linear(lstm_output_dim, config.FC_HIDDEN_DIM),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(config.FC_HIDDEN_DIM, num_nodes * config.FORECAST_HORIZON)
)
```
