# XGB

```py
import pandas as pd
import numpy as np
import os
import optuna
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Uyarıları kapat
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")


def load_data(data_dir):
    """Veri setlerini yükler ve ID sütunlarını ayıklar."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    sample_sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))

    test_ids = test['id'] if 'id' in test.columns else sample_sub['id']
    train = train.drop(columns=['id']) if 'id' in train.columns else train
    test = test.drop(columns=['id']) if 'id' in test.columns else test
    
    return train, test, test_ids


def add_astronomy_features(df):
    """Astronomik özellik mühendisliği adımlarını uygular."""
    df = df.copy()
    
    # Renk Endeksleri
    df['u_g'] = df['u'] - df['g']
    df['g_r'] = df['g'] - df['r']
    df['r_i'] = df['r'] - df['i']
    df['i_z'] = df['i'] - df['z']
    df['u_r'] = df['u'] - df['r']
    
    # Redshift dönüşümü (signed log1p)
    df['log_redshift_signed'] = np.sign(df['redshift']) * np.log1p(np.abs(df['redshift']))
    
    # Magnitüd istatistikleri
    mag_cols = ['u', 'g', 'r', 'i', 'z']
    df['mag_sum'] = df[mag_cols].sum(axis=1)
    df['mag_std'] = df[mag_cols].std(axis=1)
    df['mag_max_min_diff'] = df[mag_cols].max(axis=1) - df[mag_cols].min(axis=1)
    
    # Trigonometrik özellikler (alpha, delta)
    df['alpha_sin'] = np.sin(np.deg2rad(df['alpha']))
    df['alpha_cos'] = np.cos(np.deg2rad(df['alpha']))
    df['delta_sin'] = np.sin(np.deg2rad(df['delta']))
    df['delta_cos'] = np.cos(np.deg2rad(df['delta']))
    
    # Etkileşim özellikleri (redshift x renk)
    df['redshift_u_g'] = df['redshift'] * df['u_g']
    df['redshift_g_r'] = df['redshift'] * df['g_r']
    
    # Kategorik dönüşümler
    for col in ['spectral_type', 'galaxy_population']:
        df[col] = df[col].astype('category')
        
    return df


def optimize_hyperparameters(X, y, n_trials=15):
    """Optuna kullanarak XGBoost hiperparametre optimizasyonu yapar."""
    
    def objective(trial):
        params = {
            'objective': 'multi:softprob',
            'eval_metric': 'mlogloss',
            'verbosity': 0,
            'use_label_encoder': False,
            'tree_method': 'hist',
            'enable_categorical': True,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 1),
        }
        
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = []
        
        for t_idx, v_idx in skf.split(X, y):
            model = XGBClassifier(**params, n_estimators=1000, random_state=42, early_stopping_rounds=50)
            model.fit(X.iloc[t_idx], y.iloc[t_idx],
                      eval_set=[(X.iloc[v_idx], y.iloc[v_idx])],
                      verbose=False)
            preds = model.predict(X.iloc[v_idx])
            scores.append(balanced_accuracy_score(y.iloc[v_idx], preds))
            
        return np.mean(scores)

    print("Optuna ile XGBoost hiperparametre optimizasyonu başlıyor...")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    print(f"En iyi parametreler: {study.best_params}")
    return study.best_params


def train_evaluate_cv(X, y, test_df, best_params, n_splits=5):
    """K-Fold Cross Validation ile modeli eğitir, OOF ve test tahminlerini üretir."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    test_preds = np.zeros((len(test_df), len(np.unique(y))))
    oof_preds = np.zeros((len(X), len(np.unique(y))))
    feature_importance_df = pd.DataFrame()

    for fold, (t_idx, v_idx) in enumerate(skf.split(X, y)):
        model = XGBClassifier(
            **best_params,
            n_estimators=10000,
            objective='multi:softprob',
            eval_metric='mlogloss',
            verbosity=0,
            use_label_encoder=False,
            tree_method='hist',
            enable_categorical=True,                          
            early_stopping_rounds=200,
            random_state=42
        )
        
        model.fit(X.iloc[t_idx], y.iloc[t_idx],
                  eval_set=[(X.iloc[v_idx], y.iloc[v_idx])],
                  verbose=False)
        
        # Tahminler
        oof_preds[v_idx] = model.predict_proba(X.iloc[v_idx])
        test_preds += model.predict_proba(test_df) / n_splits
        
        # Önem dereceleri
        fold_imp = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_,
            'fold': fold + 1
        })
        feature_importance_df = pd.concat([feature_importance_df, fold_imp])
        print(f"Fold {fold+1} tamamlandı.")
        
    return oof_preds, test_preds, feature_importance_df


def plot_performance_metrics(y_true, oof_preds, class_names):
    """Model performans metriklerini hesaplar, yazdırır ve görselleştirir."""
    oof_pred_class = np.argmax(oof_preds, axis=1)
    oof_balanced_acc = balanced_accuracy_score(y_true, oof_pred_class)
    
    print(f"\nOut-of-Fold Balanced Accuracy: {oof_balanced_acc:.6f}")
    print("\nClassification Report:")
    print(classification_report(y_true, oof_pred_class, target_names=class_names))

    cm = confusion_matrix(y_true, oof_pred_class)
    print("\nConfusion Matrix (raw):")
    print(cm)

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    print("\nConfusion Matrix (normalized):")
    print(np.round(cm_norm, 3))

    # Matris Görselleştirmeleri
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title(f'XGBoost Confusion Matrix (OOF) - Balanced Acc: {oof_balanced_acc:.4f}')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title('XGBoost Normalized Confusion Matrix (OOF)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.show()


def report_feature_importance(feature_importance_df):
    """Özelliklerin önem derecelerini özetler ve yazdırır."""
    importance_summary = feature_importance_df.groupby('feature')['importance'].mean().sort_values(ascending=False)
    print("\nFeature Importance (ortalama gain):")
    print(importance_summary)
    return importance_summary


def create_submission(test_ids, test_preds, encoder, output_path="submission_xgb.csv"):
    """Final tahminleri sınıflara geri dönüştürerek teslim dosyasını kaydeder."""
    submission = pd.DataFrame({
        'id': test_ids,
        'class': encoder.inverse_transform(np.argmax(test_preds, axis=1))
    })
    submission.to_csv(output_path, index=False)
    print(f"\nSubmission dosyası oluşturuldu: {output_path}")


# ==========================================
# ANA ÇALIŞTIRMA BLOĞU (MAIN FLOW)
# ==========================================
if __name__ == "__main__":
    DATA_DIR = "/kaggle/input/competitions/playground-series-s6e6/"
    
    # 1. Veri Yükleme
    train_raw, test_raw, test_ids = load_data(DATA_DIR)
    
    # 2. Özellik Mühendisliği
    train_fe = add_astronomy_features(train_raw)
    test_fe = add_astronomy_features(test_raw)
    
    # Hedef Değişken Dönüşümü
    le = LabelEncoder()
    train_fe['class'] = le.fit_transform(train_fe['class'])
    
    X = train_fe.drop(columns=['class'])
    y = train_fe['class']
    
    # 3. Hiperparametre Optimizasyonu
    best_hyperparams = optimize_hyperparameters(X, y, n_trials=15)
    
    # 4. Model Eğitimi (Cross-Validation)
    oof_predictions, test_predictions, feature_imp = train_evaluate_cv(X, y, test_fe, best_hyperparams, n_splits=5)
    
    # 5. Performans Değerlendirme & Görselleştirme
    plot_performance_metrics(y.values, oof_predictions, le.classes_)
    
    # 6. Özellik Önem Raporu
    report_feature_importance(feature_imp)
    
    # 7. Teslimat Dosyası Oluşturma
    create_submission(test_ids, test_predictions, le)

```

# LGB

```py
import pandas as pd
import numpy as np
import os
import optuna
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(data_dir):
    """Veri setlerini yükler ve ID sütunlarını ayıklar."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    sample_sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))

    test_ids = test['id'] if 'id' in test.columns else sample_sub['id']
    train = train.drop(columns=['id']) if 'id' in train.columns else train
    test = test.drop(columns=['id']) if 'id' in test.columns else test
    
    return train, test, test_ids


def add_astronomy_features(df):
    """Astronomik özellik mühendisliği adımlarını uygular."""
    df = df.copy()
    
    # Renk Endeksleri
    df['u_g'] = df['u'] - df['g']
    df['g_r'] = df['g'] - df['r']
    df['r_i'] = df['r'] - df['i']
    df['i_z'] = df['i'] - df['z']
    df['u_r'] = df['u'] - df['r']
    
    # Redshift dönüşümü (signed log1p)
    df['log_redshift_signed'] = np.sign(df['redshift']) * np.log1p(np.abs(df['redshift']))
    
    # Magnitüd istatistikleri
    mag_cols = ['u', 'g', 'r', 'i', 'z']
    df['mag_sum'] = df[mag_cols].sum(axis=1)
    df['mag_std'] = df[mag_cols].std(axis=1)
    df['mag_max_min_diff'] = df[mag_cols].max(axis=1) - df[mag_cols].min(axis=1)
    
    # Trigonometrik özellikler (alpha, delta)
    df['alpha_sin'] = np.sin(np.deg2rad(df['alpha']))
    df['alpha_cos'] = np.cos(np.deg2rad(df['alpha']))
    df['delta_sin'] = np.sin(np.deg2rad(df['delta']))
    df['delta_cos'] = np.cos(np.deg2rad(df['delta']))
    
    # Etkileşim özellikleri (redshift x renk)
    df['redshift_u_g'] = df['redshift'] * df['u_g']
    df['redshift_g_r'] = df['redshift'] * df['g_r']
    
    # Kategorik dönüşümler (LightGBM bunları otomatik algılar)
    for col in ['spectral_type', 'galaxy_population']:
        df[col] = df[col].astype('category')
        
    return df


def optimize_hyperparameters(X, y, n_trials=15):
    """Optuna kullanarak LightGBM hiperparametre optimizasyonu yapar."""
    
    def objective(trial):
        params = {
            'objective': 'multiclass',
            'metric': 'multi_logloss',
            'class_weight': 'balanced',
            'verbosity': -1,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 30, 100),
            'max_depth': trial.suggest_int('max_depth', 5, 15),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0)
        }
        
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = []
        
        for t_idx, v_idx in skf.split(X, y):
            clf = LGBMClassifier(**params, n_estimators=1000)
            clf.fit(X.iloc[t_idx], y.iloc[t_idx],
                    eval_set=[(X.iloc[v_idx], y.iloc[v_idx])],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
            preds = clf.predict(X.iloc[v_idx])
            scores.append(balanced_accuracy_score(y.iloc[v_idx], preds))
            
        return np.mean(scores)

    print("Optuna ile hiperparametre optimizasyonu başlıyor...")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    print(f"En iyi parametreler: {study.best_params}")
    return study.best_params


def train_evaluate_cv(X, y, test_df, best_params, n_splits=5):
    """K-Fold Cross Validation ile LightGBM modelini eğitir, OOF ve test tahminlerini üretir."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    test_preds = np.zeros((len(test_df), len(np.unique(y))))
    oof_preds = np.zeros((len(X), len(np.unique(y))))
    feature_importance_df = pd.DataFrame()

    for fold, (t_idx, v_idx) in enumerate(skf.split(X, y)):
        model = LGBMClassifier(
            **best_params,
            n_estimators=10000,
            objective='multiclass',
            class_weight='balanced',
            verbosity=-1
        )
        
        model.fit(X.iloc[t_idx], y.iloc[t_idx],
                  eval_set=[(X.iloc[v_idx], y.iloc[v_idx])],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
        
        # OOF Tahminleri
        oof_preds[v_idx] = model.predict_proba(X.iloc[v_idx], num_iteration=model.best_iteration_)
        # Test Tahminleri
        test_preds += model.predict_proba(test_df, num_iteration=model.best_iteration_) / n_splits
        
        # Özellik Önem Dereceleri
        fold_imp = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_,
            'fold': fold + 1
        })
        feature_importance_df = pd.concat([feature_importance_df, fold_imp])
        print(f"Fold {fold+1} tamamlandı.")
        
    return oof_preds, test_preds, feature_importance_df


def plot_performance_metrics(y_true, oof_preds, class_names):
    """Model performans metriklerini hesaplar, yazdırır ve görselleştirir."""
    oof_pred_class = np.argmax(oof_preds, axis=1)
    oof_balanced_acc = balanced_accuracy_score(y_true, oof_pred_class)
    
    print(f"\nOut-of-Fold Balanced Accuracy: {oof_balanced_acc:.6f}")
    print("\nClassification Report:")
    print(classification_report(y_true, oof_pred_class, target_names=class_names))

    cm = confusion_matrix(y_true, oof_pred_class)
    print("\nConfusion Matrix (raw):")
    print(cm)

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    print("\nConfusion Matrix (normalized):")
    print(np.round(cm_norm, 3))

    # Matris Görselleştirmeleri
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes)
    axes.set_title(f'Confusion Matrix (OOF) - Balanced Acc: {oof_balanced_acc:.4f}')
    axes.set_xlabel('Predicted')
    axes.set_ylabel('Actual')

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes)
    axes.set_title('Normalized Confusion Matrix (OOF)')
    axes.set_xlabel('Predicted')
    axes.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.show()


def report_feature_importance(feature_importance_df):
    """Özelliklerin önem derecelerini özetler ve yazdırır."""
    importance_summary = feature_importance_df.groupby('feature')['importance'].mean().sort_values(ascending=False)
    print("\nFeature Importance (ortalama):")
    print(importance_summary)
    return importance_summary


def create_submission(test_ids, test_preds, encoder, output_path="submission.csv"):
    """Final tahminleri sınıflara geri dönüştürerek teslim dosyasını kaydeder."""
    submission = pd.DataFrame({
        'id': test_ids,
        'class': encoder.inverse_transform(np.argmax(test_preds, axis=1))
    })
    submission.to_csv(output_path, index=False)
    print(f"\nSubmission dosyası oluşturuldu: {output_path}")


# ==========================================
# ANA ÇALIŞTIRMA BLOĞU (MAIN FLOW)
# ==========================================
if __name__ == "__main__":
    DATA_DIR = "/kaggle/input/competitions/playground-series-s6e6/"
    
    # 1. Veri Yükleme
    train_raw, test_raw, test_ids = load_data(DATA_DIR)
    
    # 2. Özellik Mühendisliği
    train_fe = add_astronomy_features(train_raw)
    test_fe = add_astronomy_features(test_raw)
    
    # Hedef Değişken Dönüşümü
    le = LabelEncoder()
    train_fe['class'] = le.fit_transform(train_fe['class'])
    
    X = train_fe.drop(columns=['class'])
    y = train_fe['class']
    
    # 3. Hiperparametre Optimizasyonu
    best_hyperparams = optimize_hyperparameters(X, y, n_trials=15)
    
    # 4. Model Eğitimi (Cross-Validation)
    oof_predictions, test_predictions, feature_imp = train_evaluate_cv(X, y, test_fe, best_hyperparams, n_splits=5)
    
    # 5. Performans Değerlendirme & Görselleştirme
    plot_performance_metrics(y.values, oof_predictions, le.classes_)
    
    # 6. Özellik Önem Raporu
    report_feature_importance(feature_imp)
    
    # 7. Teslimat Dosyası Oluşturma
    create_submission(test_ids, test_predictions, le)
```

# CAT

```py
import pandas as pd
import numpy as np
import os
import optuna
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(data_dir):
    """Veri setlerini yükler ve ID sütunlarını ayıklar."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    sample_sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))

    test_ids = test['id'] if 'id' in test.columns else sample_sub['id']
    train = train.drop(columns=['id']) if 'id' in train.columns else train
    test = test.drop(columns=['id']) if 'id' in test.columns else test
    
    return train, test, test_ids


def add_astronomy_features(df):
    """Astronomik özellik mühendisliği adımlarını uygular."""
    df = df.copy()
    
    # Renk Endeksleri
    df['u_g'] = df['u'] - df['g']
    df['g_r'] = df['g'] - df['r']
    df['r_i'] = df['r'] - df['i']
    df['i_z'] = df['i'] - df['z']
    df['u_r'] = df['u'] - df['r']
    
    # Redshift dönüşümü (signed log1p)
    df['log_redshift_signed'] = np.sign(df['redshift']) * np.log1p(np.abs(df['redshift']))
    
    # Magnitüd istatistikleri
    mag_cols = ['u', 'g', 'r', 'i', 'z']
    df['mag_sum'] = df[mag_cols].sum(axis=1)
    df['mag_std'] = df[mag_cols].std(axis=1)
    df['mag_max_min_diff'] = df[mag_cols].max(axis=1) - df[mag_cols].min(axis=1)
    
    # Trigonometrik özellikler (alpha, delta)
    df['alpha_sin'] = np.sin(np.deg2rad(df['alpha']))
    df['alpha_cos'] = np.cos(np.deg2rad(df['alpha']))
    df['delta_sin'] = np.sin(np.deg2rad(df['delta']))
    df['delta_cos'] = np.cos(np.deg2rad(df['delta']))
    
    # Etkileşim özellikleri (redshift x renk)
    df['redshift_u_g'] = df['redshift'] * df['u_g']
    df['redshift_g_r'] = df['redshift'] * df['g_r']
    
    # Kategorik dönüşümler (CatBoost için string/object tipinde kalabilir ancak tutarlılık için category yapıyoruz)
    for col in ['spectral_type', 'galaxy_population']:
        df[col] = df[col].astype('category')
        
    return df


def optimize_hyperparameters(X, y, cat_features, n_trials=15):
    """Optuna kullanarak CatBoost hiperparametre optimizasyonu yapar."""
    
    def objective(trial):
        params = {
            'loss_function': 'MultiClass',
            'auto_class_weights': 'Balanced',
            'verbose': 0,
            'task_type': 'CPU', # Eğer GPU kullanıyorsanız 'GPU' yapabilirsiniz
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05, log=True),
            'depth': trial.suggest_int('depth', 4, 10),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
            'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0)
        }
        
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = []
        
        for t_idx, v_idx in skf.split(X, y):
            X_tr, y_tr = X.iloc[t_idx], y.iloc[t_idx]
            X_val, y_val = X.iloc[v_idx], y.iloc[v_idx]
            
            # CatBoost Pool nesneleri
            train_pool = Pool(X_tr, y_tr, cat_features=cat_features)
            val_pool = Pool(X_val, y_val, cat_features=cat_features)
            
            clf = CatBoostClassifier(**params, iterations=1000, random_seed=42)
            clf.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50, verbose=False)
            
            preds = clf.predict(X_val)
            scores.append(balanced_accuracy_score(y_val, preds))
            
        return np.mean(scores)

    print("Optuna ile CatBoost hiperparametre optimizasyonu başlıyor...")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    print(f"En iyi parametreler: {study.best_params}")
    return study.best_params


def train_evaluate_cv(X, y, test_df, cat_features, best_params, n_splits=5):
    """K-Fold Cross Validation ile CatBoost modelini eğitir, OOF ve test tahminlerini üretir."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    test_preds = np.zeros((len(test_df), len(np.unique(y))))
    oof_preds = np.zeros((len(X), len(np.unique(y))))
    feature_importance_df = pd.DataFrame()

    for fold, (t_idx, v_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[t_idx], y.iloc[t_idx]
        X_val, y_val = X.iloc[v_idx], y.iloc[v_idx]
        
        train_pool = Pool(X_tr, y_tr, cat_features=cat_features)
        val_pool = Pool(X_val, y_val, cat_features=cat_features)
        test_pool = Pool(test_df, cat_features=cat_features)
        
        model = CatBoostClassifier(
            **best_params,
            iterations=10000,
            loss_function='MultiClass',
            auto_class_weights='Balanced',
            random_seed=42,
            verbose=0
        )
        
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=200, verbose=False)
        
        # OOF ve Test Tahminleri
        oof_preds[v_idx] = model.predict_proba(val_pool)
        test_preds += model.predict_proba(test_pool) / n_splits
        
        # Özellik Önem Dereceleri
        fold_imp = pd.DataFrame({
            'feature': X.columns,
            'importance': model.get_feature_importance(),
            'fold': fold + 1
        })
        feature_importance_df = pd.concat([feature_importance_df, fold_imp])
        print(f"Fold {fold+1} tamamlandı.")
        
    return oof_preds, test_preds, feature_importance_df


def plot_performance_metrics(y_true, oof_preds, class_names):
    """Model performans metriklerini hesaplar, yazdırır ve görselleştirir."""
    oof_pred_class = np.argmax(oof_preds, axis=1)
    oof_balanced_acc = balanced_accuracy_score(y_true, oof_pred_class)
    
    print(f"\nOut-of-Fold Balanced Accuracy: {oof_balanced_acc:.6f}")
    print("\nClassification Report:")
    print(classification_report(y_true, oof_pred_class, target_names=class_names))

    cm = confusion_matrix(y_true, oof_pred_class)
    print("\nConfusion Matrix (raw):")
    print(cm)

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    print("\nConfusion Matrix (normalized):")
    print(np.round(cm_norm, 3))

    # Matris Görselleştirmeleri
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes)
    axes.set_title(f'CatBoost Confusion Matrix (OOF) - Balanced Acc: {oof_balanced_acc:.4f}')
    axes.set_xlabel('Predicted')
    axes.set_ylabel('Actual')

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes)
    axes.set_title('CatBoost Normalized Confusion Matrix (OOF)')
    axes.set_xlabel('Predicted')
    axes.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.show()


def report_feature_importance(feature_importance_df):
    """Özelliklerin önem derecelerini özetler ve yazdırır."""
    importance_summary = feature_importance_df.groupby('feature')['importance'].mean().sort_values(ascending=False)
    print("\nFeature Importance (ortalama):")
    print(importance_summary)
    return importance_summary


def create_submission(test_ids, test_preds, encoder, output_path="submission_cat.csv"):
    """Final tahminleri sınıflara geri dönüştürerek teslim dosyasını kaydeder."""
    submission = pd.DataFrame({
        'id': test_ids,
        'class': encoder.inverse_transform(np.argmax(test_preds, axis=1))
    })
    submission.to_csv(output_path, index=False)
    print(f"\nSubmission dosyası oluşturuldu: {output_path}")


# ==========================================
# ANA ÇALIŞTIRMA BLOĞU (MAIN FLOW)
# ==========================================
if __name__ == "__main__":
    DATA_DIR = "/kaggle/input/competitions/playground-series-s6e6/"
    
    # 1. Veri Yükleme
    train_raw, test_raw, test_ids = load_data(DATA_DIR)
    
    # 2. Özellik Mühendisliği
    train_fe = add_astronomy_features(train_raw)
    test_fe = add_astronomy_features(test_raw)
    
    # Hedef Değişken Dönüşümü
    le = LabelEncoder()
    train_fe['class'] = le.fit_transform(train_fe['class'])
    
    X = train_fe.drop(columns=['class'])
    y = train_fe['class']
    
    # Kategorik Özelliklerin İsim Listesi
    categorical_features = ['spectral_type', 'galaxy_population']
    
    # 3. Hiperparametre Optimizasyonu
    best_hyperparams = optimize_hyperparameters(X, y, categorical_features, n_trials=15)
    
    # 4. Model Eğitimi (Cross-Validation)
    oof_predictions, test_predictions, feature_imp = train_evaluate_cv(X, y, test_fe, categorical_features, best_hyperparams, n_splits=5)
    
    # 5. Performans Değerlendirme & Görselleştirme
    plot_performance_metrics(y.values, oof_predictions, le.classes_)
    
    # 6. Özellik Önem Raporu
    report_feature_importance(feature_imp)
    
    # 7. Teslimat Dosyası Oluşturma
    create_submission(test_ids, test_predictions, le)
```

