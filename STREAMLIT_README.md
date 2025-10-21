# Solar Cell PCE Prediction - Streamlit Frontend

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Features

### 📊 **Prediction Page**
- Input solar cell parameters
- Get instant PCE predictions
- View predicted Voc, Jsc, FF values

### 🔍 **Data Explorer**
- Browse the dataset
- View statistics and distributions
- Interactive data visualization

### 📈 **Model Performance**
- Compare different ML models
- View feature importance
- Analyze prediction accuracy

### 💡 **Insights**
- Key performance drivers
- Optimization recommendations
- Composition analysis

## Project Structure
```
solar cell2/
├── app.py                          # Main Streamlit application
├── main.py                         # ML training script
├── Solar Cell data set.csv         # Dataset
├── plots/                          # Generated visualizations
├── requirements.txt                # Dependencies
└── STREAMLIT_README.md            # This file
```

## Usage Tips

1. **Navigation**: Use the sidebar to switch between pages
2. **Prediction**: Enter parameters and click "Predict PCE"
3. **Exploration**: View data distributions and statistics
4. **Analysis**: Check model performance and feature importance

## Next Steps

To integrate trained models:
1. Train models using `main.py`
2. Save models with pickle
3. Load models in `app.py` for predictions

## Customization

Edit `app.py` to:
- Add more input parameters
- Integrate trained ML models
- Add custom visualizations
- Modify layout and styling
