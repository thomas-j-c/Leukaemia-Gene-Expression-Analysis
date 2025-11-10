# Leukaemia-Gene-Expression-Analysis

## The Data 

The data that was used for this analysis was obtained from Kaggle: https://www.kaggle.com/datasets/brunogrisci/leukemia-gene-expression-cumida 
It contains the gene expression levels for ~23,000 genes from 64 people, who had 5 different variations of the disease. The file is 25Mb in size. 

## R Analysis

For initial analysis of the dataset, I used correlation matrices and PCA. These allowed me to assess how effective machine learning models would be when training on the data. 

<img width="1081" height="1054" alt="Heatmap_larger_noDends" src="https://github.com/user-attachments/assets/0368201b-b623-43ff-a004-b327cb2e3113" />

This heatmap shows a number of spots where the genes have high correlation, indicating that machine learning models could be useful for classification. 

<img width="1105" height="635" alt="Principal Component Plots" src="https://github.com/user-attachments/assets/6cd71bfe-8c47-4dac-b7a5-1ad779b500b0" />

These principal component plots show some separation between the classes, especially in the plot of component 1 vs 2. However, the AML subtype shows little clustering, indicating that this subtype may be harder for models to classify. 

## Machine Learning models 

Random Forests and Deep Learning models were trained using sklearn and keras, respectively. Both paradigms were trained using stratified 50 fold cross validation. The Random Forest classifier achieved > 98% accuracy, averaged over the folds. Unfortunately, the Deep Learning models averaged 40.6% accuracy on the stratified folds. The graph below shows an example of how a model's validation loss and accuracy changed over the training. 

<img width="640" height="480" alt="Loss_Acc_Adam_3k_eps_20_40_20" src="https://github.com/user-attachments/assets/7789c585-dc62-4527-87ab-8fafcc4f90c1" />

