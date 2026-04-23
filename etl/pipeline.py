from etl.extract import extract_data
from etl.load import load_data
from etl.transform import transform_data


def main():
    ratings, movies, users = extract_data()
    merged = transform_data(ratings, movies, users)
    load_data(ratings, movies, users, merged)
    print("ETL pipeline completed")


if __name__ == "__main__":
    main()

