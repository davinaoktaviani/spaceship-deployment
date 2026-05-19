import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# Feature Engineering
def feature_engineering(df):
    df = df.copy()

    df['Deck'] = df['Cabin'].apply(lambda x: x.split('/')[0] if pd.notna(x) else 'Unknown')
    df['Cabin_num'] = df['Cabin'].apply(lambda x: x.split('/')[1] if pd.notna(x) else -1).astype(float)
    df['Side'] = df['Cabin'].apply(lambda x: x.split('/')[2] if pd.notna(x) else 'Unknown')

    df['Group'] = df['PassengerId'].apply(lambda x: x.split('_')[0])
    df['Group_size'] = df.groupby('Group')['Group'].transform('count')

    spending_cols = ['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']
    df['TotalSpending'] = df[spending_cols].sum(axis=1)

    return df


# Function untuk convert ke string
def to_string(X):
    return X.astype(str)


# Build Preprocessor
def build_preprocessor():

    categorical = ['HomePlanet','CryoSleep','Destination','VIP','Deck','Side']
    numerical = ['Age','RoomService','FoodCourt','ShoppingMall','Spa','VRDeck','Cabin_num','Group_size','TotalSpending']

    # Pipeline categorical
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("to_string", FunctionTransformer(to_string)),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    # Pipeline numerical
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # ColumnTransformer
    preprocessor = ColumnTransformer([
        ("cat", cat_pipeline, categorical),
        ("num", num_pipeline, numerical)
    ])

    return preprocessor