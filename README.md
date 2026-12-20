franklynifeanyichukwu
Nexa-Valuation-Engine-
Repository navigation
Code
Issues
Pull requests
Nexa-Valuation-Engine-
/README (2).md
franklynifeanyichukwu
franklynifeanyichukwu
1 minute ago
166 lines (117 loc) · 4.18 KB

Preview

Code

Blame
Laptop Price AI -- Used Laptop Price Prediction
A machine-learning web application that estimates the selling price of a used laptop from its RAM, storage capacity, and age. The project uses a scikit-learn preprocessing and regression pipeline and a responsive Streamlit interface.

Project preview
The application provides: - A laptop price estimator with controls for RAM, storage, and device age. - A prediction display in Nigerian naira (₦). - A CSV download of the latest estimate. - An About the Model page and model availability status. - A custom red, white, and charcoal interface.

How it works
Enter the laptop's RAM, storage capacity, and age.
Select Generate price estimate.
The saved machine-learning pipeline processes the input and predicts a price.
The app displays the estimate in naira and lets you download the result as a CSV file.
Model inputs
Feature Description

ram_gb Installed RAM in gigabytes storage_gb Storage capacity in gigabytes age_years Laptop age in years

The model predicts price in thousands of naira. The application converts the prediction to naira for display.

Technology stack
Python
Streamlit
pandas
NumPy
scikit-learn
joblib
Repository structure
laptop-price-ai/
├── app.py
├── laptop_price_model.joblib
├── requirements_app.txt
└── README.md
If you also upload your training notebook or prediction script, add them to this structure and update the list above.

Run the application locally
1. Clone the repository
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
Replace the URL with your own GitHub repository URL.

2. Create and activate a virtual environment (recommended)
Windows

python -m venv .venv
.venv\Scripts\activate
macOS / Linux

python3 -m venv .venv
source .venv/bin/activate
3. Install dependencies
pip install -r requirements_app.txt
4. Start the Streamlit app
streamlit run app.py
Streamlit will provide a local address, usually:

http://localhost:8501
Open that address in your browser.

Deploy on Streamlit Community Cloud
Push the project files to a GitHub repository.
Sign in to Streamlit Community Cloud.
Choose Create app and connect your GitHub account.
Select your repository, branch, and app.py as the main file.
Deploy the app.
Make sure laptop_price_model.joblib is included in the repository and is in the same directory as app.py, because the app loads the model from that location.

Important note about the model
The model was developed using synthetic/example data. Its predictions are useful for demonstrating the machine-learning workflow, but they should not be treated as verified market valuations. For reliable real-world use, train and evaluate the pipeline using a representative dataset of actual laptop sales, including relevant details such as brand, model, processor, condition, and location where available.

Predictions may be inaccurate for devices or specifications that are not well represented in the training data.

Troubleshooting
The app says the model file is missing

Check that laptop_price_model.joblib is in the same folder as app.py.
Check that the filename and spelling match exactly.
A dependency cannot be imported

pip install -r requirements_app.txt
The Streamlit command is not recognised

Try:

python -m streamlit run app.py
Future improvements
Train with a larger real-world laptop sales dataset.
Add brand, processor, graphics, condition, and screen-size features.
Compare regression algorithms and report evaluation metrics.
Add input validation and prediction confidence or uncertainty information.
Track model versions and retraining dates.
Author
Created as a machine-learning and deployment project.

If you use or build on this project, feel free to ⭐ the repository.

