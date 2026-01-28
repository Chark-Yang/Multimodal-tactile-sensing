function [trainedClassifier, validationAccuracy] = trainClassifier(trainingData)
% [trainedClassifier, validationAccuracy] = trainClassifier(trainingData)

% Returns the trained classifier and its accuracy. The following code recreates a classification model trained in a classification learner. you can use it
% The generated code automatically trains the same model on new data, or it learns how to train the model programmatically.
%返回训练好的分类器及准确度；下面的代码重新创建了一个分类模型，该分类模型在分类学习者中进行训练，你可以使用它
%生成的代码自动在新数据上训练同一个模型，或者说它学习怎样更有进展的去训练这个模型
% input:
%       trainingData: A matrix with the same number of columns and data types as the matrix imported into the app.
% 输入：训练数据  ：一个有列数和数据类型相同的矩阵
%
% output:
%       trainedClassifier: A structure containing the trained classifier. This structure contains various information about the trained points
%       Fields for classifier information.
%
%       trainedClassifier.predictFcn: A function that predicts new data.
%
%       validationAccuracy: Double containing accuracy percentage. In the app, the Models pane displays each
%       Overall accuracy score for % models.
% 输出：训练好的分类器：包含训练好的分类器的结构体，包含了各种各样的信息
%        预测函数：预测新数据的函数
%        验证准确率：包含准确率百分比，显示每个模型的总体准确率得分
% Use this code to train a model on new data. To retrain the classifier, use the original data or new data as input parameters
% 用这个代码去在新数据上训练模型；如果要重新训练分类器，用原始数据或者新数据作为输入变量
% trainingData Call this function from the command line.
%
% For example, to retrain a classifier trained on the original dataset T, enter:
% [trainedClassifier, validationAccuracy] = trainClassifier(T)
%
% To use the returned "trainedClassifier" to make predictions on new data T2, use
% yfit = trainedClassifier.predictFcn(T2)
%
% T2 must be a matrix containing only predictor columns for training. For details please enter:
% trainedClassifier.HowToPredict



% Convert input to table
%将输入矩阵转换成表格形式，并命名三列分别为column_1, column_2, column_3
inputTable = array2table(trainingData, 'VariableNames', {'column_1', 'column_2', 'column_3'});

%前2列为特征变量
% 细胞元组，相当于给前2列命名
predictorNames = {'column_1', 'column_2'};
% （行选择，列选择）：是选择所有行，predictorNames是选择对应名称的列
predictors = inputTable(:, predictorNames);

%第3列为响应变量
response = inputTable.column_3;
%标记2个特征变量都是连续性变量（非类别型）
%非类别就是说明是连续性数据，可以直接进行运算，类别性的数据需要进行分类，比如性别、城市
%其实也没有使用到，因为后面的classificationEnsemble属性中也没有对应的名称
isCategoricalPredictor = [false, false];

% train classifier
% The following code specifies all classifier options and trains the classifier.
% 创建决策树模板，设置最大分裂次数为226
template = templateTree(...
    'MaxNumSplits', 226);
% 使用Bagging方法训练集成分类器
% 使用30个基学习器
% 使用前面定义的决策树模板
% 指定分类标签为1-10（10分类问题）
% fitcensemble 是MATLAB 中用于训练集成分类模型的核心函数，fit 训练；c是分类（Classification），ensemble = 集成/集合
% 在这里使用fitcensemble完成了模型训练，训练的时候需要提供特征变量和响应变量，即数据和标签；训练好的模型就直接存储在classificationEnsemble中，
classificationEnsemble = fitcensemble(...
    predictors, ...
    response, ...
    'Method', 'Bag', ...
    'NumLearningCycles', 30, ...
    'Learners', template, ...
    'ClassNames', [1; 2; 3; 4; 5; 6; 7; 8; 9; 10]);

% Use the prediction function to create the result structure
% 预测函数构建
% 创建三个函数句柄：1、数据预处理函数（将输入矩阵转换成表格）2、预测函数（使用训练好的集成模型进行预测）3、组合函数：先预处理再预测
% @（x）是匿名函数，比较灵活方便，参数为x
% array2table(x, 'VariableNames', predictorNames)：函数体,将输入矩阵x转换为表格，并赋予正确的列名
% predict(classificationEnsemble,x)：函数体,使用训练好的集成模型进行预测;
% predict是MATLAB内置的预测函数,输入：训练好的模型 + 新数据,输出：预测的类别标签
% trainedClassifier.predictFcn预测管道的作用是把多个函数封装在一起，虽然上面2个函数都是x，但是x在预测管道中对应的是不一样的；
% 预测管道可以防止用户错误，忘记修改别名等等，调用的时候也更方便

predictorExtractionFcn = @(x) array2table(x, 'VariableNames', predictorNames);
ensemblePredictFcn = @(x) predict(classificationEnsemble, x);
trainedClassifier.predictFcn = @(x) ensemblePredictFcn(predictorExtractionFcn(x));

% Add fields to the result structure
%相当于产品包装，ClassificationEnsemble产品核心功能；About产品生产信息和厂家标识；HowToPredict 产品使用说明书
%在预测的时候只需要提供数据即可，数据中包含2个特征列
trainedClassifier.ClassificationEnsemble = classificationEnsemble;
trainedClassifier.About = 'This structure is a trained model exported from Classification Learner R2021b.';
trainedClassifier.HowToPredict = sprintf('To make predictions on a new predictor column matrix \n \nX must contain exactly 2 columns because this model is trained with 2 predictors. \nX must contain only \npredictor columns in the exact same order and format as the training data. Do not include response columns or any columns that are not imported into the app. \n \nFor more information, see <a href="matlab:helpview(fullfile(docroot, ''stats'', ''stats.map''), ''appclassification_exportmodeltoworkspace'')">How to predict using an exported model</a>.');

% Extract predictors and responses
% The following code processes the data into a suitable shape for training the model.
%
% Convert input to table
% 重新准备数据，与前面重复
inputTable = array2table(trainingData, 'VariableNames', {'column_1', 'column_2', 'column_3'});

predictorNames = {'column_1', 'column_2'};
predictors = inputTable(:, predictorNames);
response = inputTable.column_3;
isCategoricalPredictor = [false, false];

% Perform cross validation
% 对训练好的模型进行5折交叉验证
partitionedModel = crossval(trainedClassifier.ClassificationEnsemble, 'KFold', 5);

% Calculate verification prediction
% 获取交叉验证的预测结果和得分
[validationPredictions, validationScores] = kfoldPredict(partitionedModel);

% Calculate verification accuracy
% 计算验证准确率
validationAccuracy = 1 - kfoldLoss(partitionedModel, 'LossFun', 'ClassifError');
