import argparse
from pathlib import Path
from textblob import Textblob
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(description="Functional stock market prediction script.")
    parser.add_argument("--symbol", default="AAPL", help="Ticker symbol to analyze")
    parser.add_argument("--period", default="3y", help="History period to download")
    parser.add_argument("--interval", default="1d", help="Historical data interval")
    parser.add_argument("--model-path", default="stock_model.joblib", help="Path to save or load the trained model")
    parser.add_argument("--train", action="store_true", help="Train a new model")
    parser.add_argument("--predict", action="store_true", help="Forecast the next closing price")
    parser.add_argument("--force-train", action="store_true", help="Force training even if a model file already exists")
    return parser.parse_args()


def fetch_history(symbol: str, period: str = "3y", interval: str = "1d") -> pd.DataFrame:
    return yf.download(symbol, period=period, interval=interval, progress=False)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df["pct_change_1"] = df["Close"].pct_change(1)
    df["pct_change_5"] = df["Close"].pct_change(5)
    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_10"] = df["Close"].rolling(10).mean()
    df["std_5"] = df["Close"].rolling(5).std()
    df["std_10"] = df["Close"].rolling(10).std()
    df["volume_change"] = df["Volume"].pct_change(1)
    df["day_of_week"] = df.index.dayofweek
    df["target"] = df["Close"].shift(-1)
    return df.dropna()


def build_dataset(df: pd.DataFrame):
    features = [
        "Close",
        "Volume",
        "pct_change_1",
        "pct_change_5",
        "ma_5",
        "ma_10",
        "std_5",
        "std_10",
        "volume_change",
        "day_of_week",
    ]
    X = df[features].values
    y = df["target"].values
    return X, y, features


def train_model(X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model


def evaluate_model(model: RandomForestRegressor, X: np.ndarray, y: np.ndarray) -> dict:
    preds = model.predict(X)
    mse = mean_squared_error(y, preds)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y, preds)),
    }


def save_model(model: RandomForestRegressor, path: Path) -> None:
    joblib.dump(model, path)


def load_model(path: Path) -> RandomForestRegressor:
    return joblib.load(path)


def get_latest_feature_row(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    latest = df.iloc[[-1]]
    return latest[feature_columns].values


def print_evaluation(metrics: dict) -> None:
    print("Model evaluation results:")
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  R2: {metrics['r2']:.6f}")


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)

    raw_data = fetch_history(args.symbol, args.period, args.interval)
    if raw_data.empty:
        raise SystemExit(f"No historical data available for '{args.symbol}'.")

    feature_data = build_features(raw_data)
    X, y, feature_columns = build_dataset(feature_data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = None
    if args.train or args.force_train or not model_path.exists():
        model = train_model(X_train, y_train)
        save_model(model, model_path)
        print(f"Trained model saved to: {model_path.resolve()}")
    else:
        model = load_model(model_path)
        print(f"Loaded model from: {model_path.resolve()}")

    if args.predict:
        next_price = float(model.predict(get_latest_feature_row(feature_data, feature_columns))[0])
        print(f"Predicted next closing price for {args.symbol}: {next_price:.2f}")
    else:
        metrics = evaluate_model(model, X_test, y_test)
        print_evaluation(metrics)
        print("Run with --predict to forecast the next trading day close.")


if __name__ == "__main__":
    main()
