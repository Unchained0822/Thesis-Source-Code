import os
import pandas as pd

RAW_DIR = r".\data\raw\ieee"
OUT_DIR = r".\data\raw\ieee_merged"
os.makedirs(OUT_DIR, exist_ok=True)

def merge_files(tx_path, id_path, out_path):
    print(f"\nLoading:\n  {tx_path}\n  {id_path}")
    tx = pd.read_csv(tx_path)
    ident = pd.read_csv(id_path)

    print(f"Transaction shape: {tx.shape}")
    print(f"Identity shape    : {ident.shape}")

    # LEFT JOIN: keep all transaction rows, attach identity columns when available
    merged = tx.merge(ident, on="TransactionID", how="left")

    print(f"Merged shape      : {merged.shape}")

    # Save merged output
    merged.to_csv(out_path, index=False)
    print(f"✅ Saved merged file to: {out_path}")

if __name__ == "__main__":
    train_tx = os.path.join(RAW_DIR, "train_transaction.csv")
    train_id = os.path.join(RAW_DIR, "train_identity.csv")
    test_tx  = os.path.join(RAW_DIR, "test_transaction.csv")
    test_id  = os.path.join(RAW_DIR, "test_identity.csv")

    out_train = os.path.join(OUT_DIR, "ieee_train_merged.csv")
    out_test  = os.path.join(OUT_DIR, "ieee_test_merged.csv")

    merge_files(train_tx, train_id, out_train)
    merge_files(test_tx, test_id, out_test)

    print("\n=== DONE ===")
    print("You now have:")
    print(f" - {out_train}")
    print(f" - {out_test}")
