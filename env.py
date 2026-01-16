import os
import sys
import importlib


def check_setup():
    print("--- CRIME FORECASTING APP: ENVIRONMENT CHECK ---\n")

    # 1. Check Libraries
    libraries = ['flask', 'pandas', 'catboost', 'sklearn']
    lib_status = True
    print("[1/4] Checking Libraries...")
    for lib in libraries:
        try:
            importlib.import_module(lib)
            print(f"  ✅ {lib} is installed.")
        except ImportError:
            print(f"  ❌ {lib} is NOT installed. Run: pip install {lib}")
            lib_status = False

    # 2. Check File Structure
    print("\n[2/4] Checking Folder Structure...")
    required_files = {
        "Main App": "app.py",
        "District Model": "district_model.cbm",
        "Count Model": "count_model.cbm",
        "Home Page": "templates/index.html",
        "Result Page": "templates/result.html"
    }
    file_status = True
    for name, path in required_files.items():
        if os.path.exists(path):
            print(f"  ✅ {name} found at: {path}")
        else:
            print(f"  ❌ {name} MISSING! Expected at: {path}")
            file_status = False

    # 3. Check Model Loading
    print("\n[3/4] Testing Model Loading...")
    if file_status and lib_status:
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
            m1 = CatBoostClassifier().load_model('district_model.cbm')
            m2 = CatBoostRegressor().load_model('count_model.cbm')
            print("  ✅ Both models loaded successfully into memory.")
        except Exception as e:
            print(f"  ❌ Error loading models: {e}")
            file_status = False
    else:
        print("  ⚠️ Skipping model test due to missing files/libraries.")

    # 4. Final Verdict
    print("\n[4/4] Final Verdict:")
    if lib_status and file_status:
        print("  🚀 EVERYTHING IS READY! You can run: python app.py")
    else:
        print("  🚨 FIX THE ERRORS ABOVE before trying to run the app.")


if __name__ == "__main__":
    check_setup()