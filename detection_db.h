#pragma once
#include <QSqlDatabase>
#include <QSqlQuery>
#include <QString>
#include <QVector>
#include <QDateTime>

struct DetectionRecord {
    int      id = 0;
    QString  imagePath;
    QString  modelPath;
    QString  modelType;
    QString  className;
    int      classId = -1;
    float    confidence = 0.f;
    float    x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    float    boxWidth = 0.f, boxHeight = 0.f;
    float    centerX = 0.f, centerY = 0.f;
    float    boxArea = 0.f;
    int      imageWidth = 0, imageHeight = 0;
    float    confThreshold = 0.f;
    float    nmsThreshold = 0.f;
    QString  backend;
    QString  resultImagePath;
    QDateTime timestamp;
};

// 每次检测后按 classId 汇总的统计数据
struct ClassStat {
    QString className;
    int     count = 0;
    float   avgConfidence = 0.f;
};

struct TrainingRecord {
    int      id = 0;
    QString  datasetPath;
    QString  modelPath;
    QString  outputDir;
    QString  bestModelPath;
    QString  lastModelPath;
    int      epochs = 0;
    int      batch = 0;
    int      imageSize = 0;
    QString  device;
    float    finalPrecision = 0.f;
    float    finalRecall = 0.f;
    float    finalMap50 = 0.f;
    float    finalMap5095 = 0.f;
    float    finalTrainBoxLoss = 0.f;
    float    finalValBoxLoss = 0.f;
    QString  resultsCsvPath;
    QString  status;
    QDateTime timestamp;
};

class DetectionDB
{
public:
    DetectionDB();
    ~DetectionDB();

    bool open(const QString &dbPath);
    void close();
    bool isOpen() const { return m_db.isOpen(); }

    // 保存一批检测结果（同一张图片的所有框）
    bool saveDetections(const QString &imagePath,
                        const QVector<DetectionRecord> &records);

    // 查询最近 limit 条记录（用于历史表格）
    QVector<DetectionRecord> queryRecent(int limit = 200) const;

    // 按类别统计
    QVector<ClassStat> queryClassStats() const;

    // 清空全部记录
    bool clearAll();
    bool saveTrainingResult(const TrainingRecord &record);

    QString lastError() const { return m_lastError; }

private:
    QSqlDatabase m_db;
    QString      m_lastError;
    QString      m_connName;

    bool migrateTable();
    bool createTable();
};
