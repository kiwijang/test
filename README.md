@ 預測趨勢(0052)

智慧金融與機器學習的期末結果，經歷多次改版這是最終版(可以實際拿來使用)。
選用四種 model ，用 OLS 分析相關性、中間嘗試用 LASSO L1 篩選特徵。最後選擇 transformer 繼續改進。
從原本 55% 準確率提升到 77%。
transformer 模型，54 個特徵。

# .bat 快速執行

predict_refresh.bat

- 只預測，刷新資料

- update_refresh.bat

增量微調，刷新資料

- train_refresh.bat

完整重訓，刷新資料

結果:
```
[1/4] 讀取 Yahoo 與 FRED 資料...                                                                       
更新 Yahoo 資料: 0052.TW                                                                               
更新 Yahoo 資料: 0050.TW                                                                               
更新 Yahoo 資料: ^SOX                                                                                  
更新 Yahoo 資料: HG=F                                                                                  
更新 Yahoo 資料: TIP                                                                                   
更新 Yahoo 資料: ^VIX                                                                                  
更新 Yahoo 資料: TWD=X                                                                                 
更新 Yahoo 資料: DX-Y.NYB                                                                              
更新 Yahoo 資料: ^TNX                                                                                  
更新 Yahoo 資料: TSM                                                                                   
更新 Yahoo 資料: ^NDX
更新 Yahoo 資料: QQQ
更新 Yahoo 資料: ^TWII
更新 Yahoo 資料: EWT
更新 FRED 資料: UMCSENT
更新 FRED 資料: PAYEMS
更新 FRED 資料: RSAFS
[2/4] 依發布日對齊金融與總經資料...
[3/4] 建立日頻特徵...
已平滑處理 1 筆 0052.TW 異常日報酬率。
[4/4] 建立動態門檻分類標籤...
標籤分布:
target_label
0.0    641
1.0    680
2.0    763
3.0    642
Name: count, dtype: int64
方向標籤分布 (0=跌, 1=漲):
target_label
0    1405
1    1321
Name: count, dtype: int64
特徵與標籤對齊後，共計 2726 筆可用資料。
使用裝置: cuda
資料切分: train=1763, val=401, test=538 (sequence samples)

開始訓練 Transformer，seed=42...
Seed 42 | Epoch [1/200], Train Loss: 0.6664, Val Loss: 0.5963
Seed 42 | Epoch [10/200], Train Loss: 0.4557, Val Loss: 0.4380
Seed 42 | Epoch [20/200], Train Loss: 0.4251, Val Loss: 0.4490
Seed 42 | Epoch [30/200], Train Loss: 0.4154, Val Loss: 0.4595
Seed 42 | Early stopping at epoch 33; best epoch 8.

開始訓練 Transformer，seed=7...
Seed 7 | Epoch [1/200], Train Loss: 0.6644, Val Loss: 0.5955
Seed 7 | Epoch [10/200], Train Loss: 0.4614, Val Loss: 0.4407
Seed 7 | Epoch [20/200], Train Loss: 0.4226, Val Loss: 0.4452
Seed 7 | Epoch [30/200], Train Loss: 0.4097, Val Loss: 0.4565
Seed 7 | Early stopping at epoch 37; best epoch 12.

開始訓練 Transformer，seed=21...
Seed 21 | Epoch [1/200], Train Loss: 0.6552, Val Loss: 0.5879
Seed 21 | Epoch [10/200], Train Loss: 0.4617, Val Loss: 0.4298
Seed 21 | Epoch [20/200], Train Loss: 0.4221, Val Loss: 0.4323
Seed 21 | Epoch [30/200], Train Loss: 0.3973, Val Loss: 0.4551
Seed 21 | Epoch [40/200], Train Loss: 0.3837, Val Loss: 0.4645
Seed 21 | Early stopping at epoch 41; best epoch 16.

Validation 選出的最佳 epoch: seed 42: epoch 8, seed 7: epoch 12, seed 21: epoch 16

用 train+validation 重訓最終模型，seed=42, epochs=8...
Seed 42 | Final Epoch [1/8], Train Loss: 0.6536
Seed 42 | Final Epoch [8/8], Train Loss: 0.4569

用 train+validation 重訓最終模型，seed=7, epochs=12...
Seed 7 | Final Epoch [1/12], Train Loss: 0.6510
Seed 7 | Final Epoch [10/12], Train Loss: 0.4508
Seed 7 | Final Epoch [12/12], Train Loss: 0.4419

用 train+validation 重訓最終模型，seed=21, epochs=16...
Seed 21 | Final Epoch [1/16], Train Loss: 0.6417
Seed 21 | Final Epoch [10/16], Train Loss: 0.4525
Seed 21 | Final Epoch [16/16], Train Loss: 0.4329

============================================================
Transformer 評估結果
============================================================
Accuracy       : 0.7751
F1 (Macro)     : 0.7740
F1 (Weighted)  : 0.7743
MSE            : 0.2249
Sharpe         : 2.0334

Classification Report:
              precision    recall  f1-score   support

        Down     0.7542    0.8285    0.7896       274
          Up     0.8017    0.7197    0.7585       264

    accuracy                         0.7751       538
   macro avg     0.7779    0.7741    0.7740       538
weighted avg     0.7775    0.7751    0.7743       538


已保存模型與 scaler: C:\Users\阿米\Documents\final\test\daily_transformer_outputs\checkpoints

============================================================
預測下一日方向
============================================================
最新資料日期: 2026-07-03
預測目標日期: 最新資料的下一個交易日
次日預測標籤: 0
次日方向    : 跌
預測機率    : Down=0.5790, Up=0.4210
```