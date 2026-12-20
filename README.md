# NexaValuation Engine

### Intelligent Laptop Valuation Platform

NexaValuation Engine is a machine-learning application designed to
estimate the resale value of used laptops. It analyses key device
specifications to produce a price estimate through a simple, modern web
interface.

## Project Overview

Buying or selling a used laptop can be difficult when there is
uncertainty about its value. NexaValuation Engine provides an accessible
way to estimate a laptop's price using three key details: RAM, storage
capacity, and device age.

The project demonstrates how machine learning can support practical
pricing decisions through an easy-to-use application.

## Key Features

-   **AI-powered price estimation:** Generates an estimated laptop
    resale value from device specifications.
-   **Specification-based predictions:** Uses RAM, storage capacity, and
    laptop age as model inputs.
-   **Simple user experience:** Provides a clean, responsive interface
    for entering device information and viewing results.
-   **Instant results:** Displays the estimated value in Nigerian naira.
-   **Downloadable results:** Allows users to download an individual
    estimate as a CSV file.
-   **Integrated machine-learning pipeline:** Uses a saved model
    pipeline that includes preprocessing and regression.

## Technology

The project is built with Python and uses Streamlit for the web
interface, alongside widely used data science and machine-learning
libraries.

## How It Works

Users enter the laptop's RAM, storage capacity, and age. The application
sends these details through the trained machine-learning pipeline, which
returns an estimated price. The result is presented in Nigerian naira
and can be downloaded for reference.

## Project Purpose

This project was developed to demonstrate an end-to-end machine-learning
workflow, from data preprocessing and model training to saving a trained
model and making predictions through a web application.

It also provides a foundation for future improvements, including richer
device specifications and training with real-world sales data.

## Model Information and Limitations

The current model was trained using synthetic/example data. Its
predictions are intended for demonstration and learning purposes and
should not be treated as verified market prices or professional
valuations.

Prediction quality will depend on the quality, size, and
representativeness of the training data. A future production version
should be trained and evaluated using reliable records of actual laptop
sales.

## Future Development

Planned opportunities for improvement include:

-   Incorporating laptop brand and model.
-   Including processor, graphics, screen size, and device condition.
-   Training and evaluating the model with real-world sales data.
-   Comparing multiple machine-learning algorithms.
-   Improving model monitoring and prediction reliability.

## Author

**Franklin Ifeanyichukwu**

Developed as a machine-learning and application deployment project.

------------------------------------------------------------------------

**NexaValuation Engine --- Turning device data into informed price
estimates.**
