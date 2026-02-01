import json
import pandas as pd
import numpy as np

with open("data1.json", "r") as f:
    data = json.load(f)

df = pd.DataFrame(data)

def search(column_name):
    value = int(input(f"Enter {column_name} value to search: "))
    result = df[df[column_name] == value]
    print(result, "\nNumber of entries found:", len(result))
    return result

pd.options.display.max_rows = 999

print(df.head())
duration = df["Duration"]
pulse = df["Pulse"]
max_pulse = df["Maxpulse"]
calories = df["Calories"]

print("--------------Maximum and Minimum Values---------------")

print("Maximum Duration:", duration.max(), " || Minimum Duration:", duration.min())
print("Maximum Pulse:", pulse.max(), " || Minimum Pulse:", pulse.min())
print("Maximum Maxpulse:", max_pulse.max(), " || Minimum Maxpulse:", max_pulse.min())
print("Maximum Calories:", calories.max(), " || Minimum Calories:", calories.min())

print("--------------Average---------------")
print("Average Duration:", duration.mean().__round__(1))
print("Average Pulse:", pulse.mean().__round__(1))
print("Average Maxpulse:", max_pulse.mean().__round__(1))
print("Average Calories:", calories.mean().__round__(1))

print("Options: ")
choice1 = int(input("1. Find Specific Data Points\n2. Find Data Points Within a Range\n3. Sort By Columns\n4. Filter Out Data\n5. Remove Incomplete Data\n6. Fill in Incomplete Data\n7. Predict Calorie Values Along With Error\nChoose an option (1-7): "))

if choice1 == 1:
    choice2 = int(input("Which column do you want to search?\n1. Duration\n2. Pulse\n3. Maxpulse\n4. Calories\nChoose an option (1-4): "))
    if choice2 == 1:
        result = search("Duration")
    elif choice2 == 2:
        result = search("Pulse")
    elif choice2 == 3:
        result = search("Maxpulse")
    elif choice2 == 4:
        result = search("Calories")

elif choice1 == 2:
    choice2 = int(input("Which column do you want to find from?\n1. Duration\n2. Pulse\n3. Maxpulse\n4. Calories\nChoose an option (1-4): "))
    lower_bound = int(input("Enter lower bound: "))
    upper_bound = int(input("Enter upper bound: "))
    
    if choice2 == 1:
        result = df[(df["Duration"] >= lower_bound) & (df["Duration"] <= upper_bound)]
    elif choice2 == 2:
        result = df[(df["Pulse"] >= lower_bound) & (df["Pulse"] <= upper_bound)]
    elif choice2 == 3:
        result = df[(df["Maxpulse"] >= lower_bound) & (df["Maxpulse"] <= upper_bound)]
    elif choice2 == 4:
        result = df[(df["Calories"] >= lower_bound) & (df["Calories"] <= upper_bound)]
    print(result, "\nNumber of entries found:", len(result))
    
elif choice1 == 3:
        choice2 = int(input("Which column do you want to sort by?\n1. Duration\n2. Pulse\n3. Maxpulse\n4. Calories\nChoose an option (1-4): "))
        if choice2 == 1:
            result = df.sort_values(by="Duration")
        elif choice2 == 2:
            result = df.sort_values(by="Pulse")
        elif choice2 == 3:
            result = df.sort_values(by="Maxpulse")
        elif choice2 == 4:
            result = df.sort_values(by="Calories")
        print(result)

elif choice1 == 4:
    choice2 = int(input("Which column do you want to filter out by?\n1. Duration\n2. Pulse\n3. Maxpulse\n4. Calories\nChoose an option (1-4): "))
    choice3 = int(input("Filter out values greater than or less than a specific value?\n1. Greater than\n2. Less than\nChoose an option (1-2): "))
    filter_value = int(input("Enter the value to filter out (not including): "))
    if choice2 == 1:
        if choice3 == 1:
            result = df[df["Duration"] < filter_value]
        elif choice3 == 2:
            result = df[df["Duration"] > filter_value]
    elif choice2 == 2:
        if choice3 == 1:
            result = df[df["Pulse"] < filter_value]
        elif choice3 == 2:
            result = df[df["Pulse"] > filter_value]
    elif choice2 == 3:
        if choice3 == 1:
            result = df[df["Maxpulse"] < filter_value]
        elif choice3 == 2:
            result = df[df["Maxpulse"] > filter_value]
    elif choice2 == 4:
        if choice3 == 1:
            result = df[df["Calories"] < filter_value]
        elif choice3 == 2:
            result = df[df["Calories"] > filter_value]
    print(result, "\nNumber of entries found:", len(result), "\nNumber of entries removed: ", len(df) - len(result))

elif choice1 == 5:
    result = df[df["Duration"] > 0]
    result = df[df["Pulse"] > 0]
    result = df[df["Maxpulse"] > 0]
    result = df[df["Calories"] > 0]
    print(result, "\nNumber of entries found:", len(result), "\nNumber of entries removed: ", len(df) - len(result))
    
elif choice1 == 6:
    externalities = df[df.isna().any(axis=1)]
    if externalities.empty:
        print("No missing values found.")
    else:
        print("Rows with missing values:")
        print(externalities)
        print("\nMissing values per column:")
        print(df.isna().sum())

        avg_duration = df["Duration"].mean()
        avg_pulse = df["Pulse"].mean()
        avg_calories = df["Calories"].mean()
        avg_maxpulse = df["Maxpulse"].mean()

        pulse_per_duration = (avg_pulse / avg_duration) if avg_duration else 0
        calories_per_duration = (avg_calories / avg_duration) if avg_duration else 0

        regression_ok = False
        try:
            df_reg = df[["Duration", "Pulse", "Calories"]].dropna()
            if len(df_reg) >= 2:
                A = np.column_stack((df_reg["Duration"].values, df_reg["Pulse"].values, np.ones(len(df_reg))))
                y = df_reg["Calories"].values
                coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
                a, b, c = coeffs
                regression_ok = True
                print(f"\nUsing regression to estimate Calories: Calories ≈ {a:.4f}*Duration + {b:.4f}*Pulse + {c:.4f}")
            else:
                print("\nNot enough complete rows to build regression model; falling back to simple ratios.")
        except Exception:
            regression_ok = False
            print("\nRegression not available (numpy may be missing or error occurred); falling back to simple ratios.")

        def fill_row(row):
# Duration Missing
            if pd.isna(row["Duration"]):
                if (not pd.isna(row.get("Calories")) and not pd.isna(row.get("Pulse")) and regression_ok and a != 0):
                    row["Duration"] = (row["Calories"] - b * row["Pulse"] - c) / a
                elif (not pd.isna(row.get("Calories")) and calories_per_duration):
                    row["Duration"] = row["Calories"] / calories_per_duration
                elif (not pd.isna(row.get("Pulse")) and pulse_per_duration):
                    row["Duration"] = row["Pulse"] / pulse_per_duration
                else:
                    row["Duration"] = avg_duration
# Pulse Missing
            if pd.isna(row["Pulse"]):
                if (not pd.isna(row.get("Calories")) and not pd.isna(row.get("Duration")) and regression_ok and b != 0):
                    row["Pulse"] = (row["Calories"] - a * row["Duration"] - c) / b
                elif pulse_per_duration:
                    row["Pulse"] = row["Duration"] * pulse_per_duration
                else:
                    row["Pulse"] = avg_pulse
# Calories Missing
            if pd.isna(row["Calories"]):
                if (not pd.isna(row.get("Duration")) and not pd.isna(row.get("Pulse")) and regression_ok):
                    row["Calories"] = a * row["Duration"] + b * row["Pulse"] + c
                else:
                    row["Calories"] = row["Duration"] * calories_per_duration if calories_per_duration else avg_calories
# Maxpulse Missing (Can"t really do much about this one)
            if pd.isna(row["Maxpulse"]):
                row["Maxpulse"] = avg_maxpulse

            return row

        df_filled = df.copy()
        df_filled = df_filled.apply(fill_row, axis=1)

        filled_rows = df_filled.loc[externalities.index]
        print("\nFilled rows (proposed):")
        print(filled_rows)

        save = input("Replace the missing values in the original DataFrame with these filled values? (y/n): ")
        if save.lower() == "y":
            df.update(df_filled)
            print("Missing values filled in the original DataFrame.")
        else:
            print("No changes saved to the original DataFrame.")

elif choice1 == 7:
    # ex_duration = int(input("Enter Duration value: "))
    # ex_pulse = int(input("Enter Pulse value: "))
    
    avg_duration = df["Duration"].mean()
    avg_pulse = df["Pulse"].mean()
    avg_calories = df["Calories"].mean()
    avg_maxpulse = df["Maxpulse"].mean()

    pulse_per_duration = (avg_pulse / avg_duration) if avg_duration else 0
    calories_per_duration = (avg_calories / avg_duration) if avg_duration else 0
    
    df_reg = df[["Duration", "Pulse", "Calories"]].dropna()
    regression_ok = False
    
    try:
        if len(df_reg) >= 2:
            A = np.column_stack((df_reg["Duration"].values, df_reg["Pulse"].values, np.ones(len(df_reg))))
            y = df_reg["Calories"].values
            coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
            a, b, c = coeffs
            regression_ok = True
            print(f"\nUsing regression to estimate Calories: Calories ≈ {a:.4f}*Duration + {b:.4f}*Pulse + {c:.4f}")
        else:
            print("\nNot enough complete rows to build regression model; falling back to simple ratios.")
    except Exception:
        regression_ok = False
        print("\nRegression not available (numpy may be missing or error occurred); falling back to simple ratios.")

    def error_calories(row):
        guess_calories = a * row["Duration"] + b * row["Pulse"] + c
        actual_calories = row["Calories"]
        return (abs(guess_calories - actual_calories)/actual_calories * 100) if actual_calories != 0 else np.nan
    df_error = {
        "Error" : df_reg.apply(error_calories, axis=1)
    }
    df_error = pd.DataFrame(df_error)
    print(f"Error values: \n{df_error}")
    
    choice3 = int(input("Filter out values greater than or less than a specific value?\n1. Greater than\n2. Less than\nChoose an option (1-2): "))
    filter_value = int(input("Enter the value to filter out (not including): "))

    if choice3 == 1:
        result = df_error[df_error["Error"] < filter_value]
    elif choice3 == 2:
        result = df_error[df_error["Error"] > filter_value]
    print(result, "\nNumber of entries found:", len(result), "\nNumber of entries removed: ", len(df_error) - len(result))
