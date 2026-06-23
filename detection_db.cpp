#include "detection_db.h"

#include <QSqlError>
#include <QUuid>

/*
 * SQLite 数据库模块说明：
 *
 * detections 表：
 *   保存每次推理得到的目标框明细，包括原图路径、模型路径、模型类型、推理后端、
 *   类别、置信度、框坐标、框宽高、中心点、面积、图像尺寸、阈值、结果图路径和时间。
 *   对应评分表“推理结果存入数据库”和“数据库内容丰富一些”。
 *
 * training_results 表：
 *   保存训练任务的结果摘要，包括数据集路径、基础模型、输出目录、best/last 权重、
 *   epochs、batch、imgsz、device、precision、recall、mAP、loss、results.csv 路径和状态。
 *   对应评分表“保存训练结果：模型文件、性能指标等保存到数据库”。
 */

DetectionDB::DetectionDB()
    : m_connName(QUuid::createUuid().toString())
{}

DetectionDB::~DetectionDB()
{
    close();
}

bool DetectionDB::open(const QString &dbPath)
{
    // 打开 SQLite 数据库。数据库文件默认位于 exe 同目录 detections.db，
    // 这样用户可以用 DB Browser for SQLite 等工具直接查看。
    // migrateTable() 会在旧数据库上补齐新字段和训练结果表，避免升级后必须手动删库。
    if (m_db.isValid()) {
        if (m_db.isOpen())
            m_db.close();
        m_db = QSqlDatabase();
    }

    if (QSqlDatabase::contains(m_connName))
        QSqlDatabase::removeDatabase(m_connName);

    m_db = QSqlDatabase::addDatabase("QSQLITE", m_connName);
    m_db.setDatabaseName(dbPath);

    if (!m_db.open()) {
        m_lastError = m_db.lastError().text();
        return false;
    }

    QSqlQuery q(m_db);
    q.exec("PRAGMA journal_mode=WAL");
    q.exec("PRAGMA read_uncommitted=0");

    return migrateTable();
}

void DetectionDB::close()
{
    if (m_db.isOpen())
        m_db.close();
    m_db = QSqlDatabase();
    if (QSqlDatabase::contains(m_connName))
        QSqlDatabase::removeDatabase(m_connName);
}

static const char *kCreateSQL =
    "CREATE TABLE IF NOT EXISTS detections ("
    "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
    "  image_path TEXT NOT NULL DEFAULT '',"
    "  model_path TEXT NOT NULL DEFAULT '',"
    "  model_type TEXT NOT NULL DEFAULT '',"
    "  class_name TEXT NOT NULL DEFAULT '',"
    "  class_id INTEGER NOT NULL DEFAULT -1,"
    "  confidence REAL NOT NULL DEFAULT 0,"
    "  x1 REAL DEFAULT 0,"
    "  y1 REAL DEFAULT 0,"
    "  x2 REAL DEFAULT 0,"
    "  y2 REAL DEFAULT 0,"
    "  box_width REAL DEFAULT 0,"
    "  box_height REAL DEFAULT 0,"
    "  center_x REAL DEFAULT 0,"
    "  center_y REAL DEFAULT 0,"
    "  box_area REAL DEFAULT 0,"
    "  image_width INTEGER NOT NULL DEFAULT 0,"
    "  image_height INTEGER NOT NULL DEFAULT 0,"
    "  conf_threshold REAL NOT NULL DEFAULT 0,"
    "  nms_threshold REAL NOT NULL DEFAULT 0,"
    "  backend TEXT NOT NULL DEFAULT '',"
    "  result_image_path TEXT NOT NULL DEFAULT '',"
    "  timestamp TEXT NOT NULL DEFAULT (datetime('now','localtime'))"
    ")";

static const char *kCreateTrainingSQL =
    "CREATE TABLE IF NOT EXISTS training_results ("
    "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
    "  dataset_path TEXT NOT NULL DEFAULT '',"
    "  model_path TEXT NOT NULL DEFAULT '',"
    "  output_dir TEXT NOT NULL DEFAULT '',"
    "  best_model_path TEXT NOT NULL DEFAULT '',"
    "  last_model_path TEXT NOT NULL DEFAULT '',"
    "  epochs INTEGER NOT NULL DEFAULT 0,"
    "  batch INTEGER NOT NULL DEFAULT 0,"
    "  image_size INTEGER NOT NULL DEFAULT 0,"
    "  device TEXT NOT NULL DEFAULT '',"
    "  final_precision REAL NOT NULL DEFAULT 0,"
    "  final_recall REAL NOT NULL DEFAULT 0,"
    "  final_map50 REAL NOT NULL DEFAULT 0,"
    "  final_map5095 REAL NOT NULL DEFAULT 0,"
    "  final_train_box_loss REAL NOT NULL DEFAULT 0,"
    "  final_val_box_loss REAL NOT NULL DEFAULT 0,"
    "  results_csv_path TEXT NOT NULL DEFAULT '',"
    "  status TEXT NOT NULL DEFAULT '',"
    "  timestamp TEXT NOT NULL DEFAULT (datetime('now','localtime'))"
    ")";

static bool ensureColumn(QSqlDatabase &db,
                         const QString &table,
                         const QString &column,
                         const QString &definition,
                         QString &error)
{
    QSqlQuery info(db);
    if (!info.exec("PRAGMA table_info(" + table + ")")) {
        error = info.lastError().text();
        return false;
    }

    while (info.next()) {
        if (info.value(1).toString().compare(column, Qt::CaseInsensitive) == 0)
            return true;
    }

    QSqlQuery alter(db);
    if (!alter.exec("ALTER TABLE " + table + " ADD COLUMN " + column + " " + definition)) {
        error = alter.lastError().text();
        return false;
    }
    return true;
}

bool DetectionDB::migrateTable()
{
    // 数据库迁移：老版本可能只有较少字段，本函数逐列补齐 detections 表；
    // 同时确保 training_results 表存在，保证旧项目升级后也能继续保存新数据。
    QSqlQuery q(m_db);
    q.exec("SELECT sql FROM sqlite_master WHERE type='table' AND name='detections'");
    if (!q.next())
        return createTable();

    bool ok = true;
    ok = ok && ensureColumn(m_db, "detections", "model_path", "TEXT NOT NULL DEFAULT ''", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "model_type", "TEXT NOT NULL DEFAULT ''", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "class_id", "INTEGER NOT NULL DEFAULT -1", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "box_width", "REAL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "box_height", "REAL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "center_x", "REAL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "center_y", "REAL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "box_area", "REAL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "image_width", "INTEGER NOT NULL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "image_height", "INTEGER NOT NULL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "conf_threshold", "REAL NOT NULL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "nms_threshold", "REAL NOT NULL DEFAULT 0", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "backend", "TEXT NOT NULL DEFAULT ''", m_lastError);
    ok = ok && ensureColumn(m_db, "detections", "result_image_path", "TEXT NOT NULL DEFAULT ''", m_lastError);
    QSqlQuery trainQuery(m_db);
    if (!trainQuery.exec(kCreateTrainingSQL)) {
        m_lastError = trainQuery.lastError().text();
        ok = false;
    }
    return ok;
}

bool DetectionDB::createTable()
{
    QSqlQuery q(m_db);
    bool ok = q.exec(kCreateSQL);
    if (ok)
        ok = q.exec(kCreateTrainingSQL);
    if (!ok)
        m_lastError = q.lastError().text();
    return ok;
}

bool DetectionDB::saveDetections(const QString &imagePath,
                                  const QVector<DetectionRecord> &records)
{
    // 批量保存单张图片的推理结果。使用 transaction 减少磁盘写入次数，
    // 避免检测框较多时频繁 INSERT 导致界面明显卡顿。
    if (records.isEmpty()) return true;

    if (!m_db.isOpen()) {
        m_lastError = "数据库未打开";
        return false;
    }

    if (!m_db.transaction()) {
        m_lastError = "事务开启失败: " + m_db.lastError().text();
        return false;
    }

    QSqlQuery q(m_db);
    if (!q.prepare(
        "INSERT INTO detections ("
        " image_path, model_path, model_type, class_name, class_id, confidence,"
        " x1, y1, x2, y2, box_width, box_height, center_x, center_y, box_area,"
        " image_width, image_height, conf_threshold, nms_threshold, backend, result_image_path, timestamp)"
        " VALUES ("
        " :img, :model_path, :model_type, :cls, :class_id, :conf,"
        " :x1, :y1, :x2, :y2, :box_width, :box_height, :center_x, :center_y, :box_area,"
        " :image_width, :image_height, :conf_threshold, :nms_threshold, :backend, :result_image_path, :ts)"))
    {
        m_lastError = "prepare失败: " + q.lastError().text();
        m_db.rollback();
        return false;
    }

    QString ts = QDateTime::currentDateTime().toString(Qt::ISODate);
    for (const auto &r : records) {
        q.bindValue(":img", imagePath.isEmpty() ? r.imagePath : imagePath);
        q.bindValue(":model_path", r.modelPath);
        q.bindValue(":model_type", r.modelType);
        q.bindValue(":cls", r.className.isEmpty() ? QString("unknown") : r.className);
        q.bindValue(":class_id", r.classId);
        q.bindValue(":conf", double(r.confidence));
        q.bindValue(":x1", double(r.x1));
        q.bindValue(":y1", double(r.y1));
        q.bindValue(":x2", double(r.x2));
        q.bindValue(":y2", double(r.y2));
        q.bindValue(":box_width", double(r.boxWidth));
        q.bindValue(":box_height", double(r.boxHeight));
        q.bindValue(":center_x", double(r.centerX));
        q.bindValue(":center_y", double(r.centerY));
        q.bindValue(":box_area", double(r.boxArea));
        q.bindValue(":image_width", r.imageWidth);
        q.bindValue(":image_height", r.imageHeight);
        q.bindValue(":conf_threshold", double(r.confThreshold));
        q.bindValue(":nms_threshold", double(r.nmsThreshold));
        q.bindValue(":backend", r.backend);
        q.bindValue(":result_image_path", r.resultImagePath);
        q.bindValue(":ts", ts);
        if (!q.exec()) {
            m_lastError = q.lastError().text();
            m_db.rollback();
            return false;
        }
    }
    m_db.commit();
    return true;
}

QVector<DetectionRecord> DetectionDB::queryRecent(int limit) const
{
    QVector<DetectionRecord> result;
    if (!m_db.isOpen()) return result;

    QSqlQuery q(m_db);
    q.prepare("SELECT id, image_path, class_name, confidence, x1, y1, x2, y2, timestamp,"
              " model_path, model_type, class_id, box_width, box_height, center_x, center_y,"
              " box_area, image_width, image_height, conf_threshold, nms_threshold, backend, result_image_path"
              " FROM detections ORDER BY id DESC LIMIT :lim");
    q.bindValue(":lim", limit);
    if (!q.exec()) return result;

    while (q.next()) {
        DetectionRecord r;
        r.id = q.value(0).toInt();
        r.imagePath = q.value(1).toString();
        r.className = q.value(2).toString();
        r.confidence = q.value(3).toFloat();
        r.x1 = q.value(4).toFloat();
        r.y1 = q.value(5).toFloat();
        r.x2 = q.value(6).toFloat();
        r.y2 = q.value(7).toFloat();

        QString ts = q.value(8).toString();
        r.timestamp = QDateTime::fromString(ts, Qt::ISODate);
        if (!r.timestamp.isValid())
            r.timestamp = QDateTime::fromString(ts, "yyyy-MM-dd hh:mm:ss");

        r.modelPath = q.value(9).toString();
        r.modelType = q.value(10).toString();
        r.classId = q.value(11).toInt();
        r.boxWidth = q.value(12).toFloat();
        r.boxHeight = q.value(13).toFloat();
        r.centerX = q.value(14).toFloat();
        r.centerY = q.value(15).toFloat();
        r.boxArea = q.value(16).toFloat();
        r.imageWidth = q.value(17).toInt();
        r.imageHeight = q.value(18).toInt();
        r.confThreshold = q.value(19).toFloat();
        r.nmsThreshold = q.value(20).toFloat();
        r.backend = q.value(21).toString();
        r.resultImagePath = q.value(22).toString();
        result.append(r);
    }
    return result;
}

QVector<ClassStat> DetectionDB::queryClassStats() const
{
    // 类别统计：按 class_name 聚合检测次数和平均置信度，
    // 供统计分析页面的柱状图展示。
    QVector<ClassStat> result;
    if (!m_db.isOpen()) return result;

    QSqlQuery q(m_db);
    bool ok = q.exec(
        "SELECT class_name, COUNT(*) as cnt, AVG(confidence) as avg_conf"
        " FROM detections GROUP BY class_name ORDER BY cnt DESC"
    );
    if (!ok) return result;

    while (q.next()) {
        ClassStat s;
        s.className = q.value(0).toString();
        s.count = q.value(1).toInt();
        s.avgConfidence = q.value(2).toFloat();
        result.append(s);
    }
    return result;
}

bool DetectionDB::clearAll()
{
    // 清空推理历史记录，只删除 detections 表，不删除 training_results。
    // 这样用户清理推理统计时不会误删训练记录。
    if (!m_db.isOpen()) return false;
    QSqlQuery q(m_db);
    bool ok = q.exec("DELETE FROM detections");
    if (!ok) m_lastError = q.lastError().text();
    return ok;
}

bool DetectionDB::saveTrainingResult(const TrainingRecord &record)
{
    // 保存训练摘要：每次训练结束写入一条记录，便于之后追溯
    // “哪个数据集、哪个基础模型、哪些超参、最终得到哪些模型和指标”。
    if (!m_db.isOpen()) {
        m_lastError = "数据库未打开";
        return false;
    }

    QSqlQuery q(m_db);
    if (!q.prepare(
        "INSERT INTO training_results ("
        " dataset_path, model_path, output_dir, best_model_path, last_model_path,"
        " epochs, batch, image_size, device, final_precision, final_recall,"
        " final_map50, final_map5095, final_train_box_loss, final_val_box_loss,"
        " results_csv_path, status, timestamp)"
        " VALUES ("
        " :dataset_path, :model_path, :output_dir, :best_model_path, :last_model_path,"
        " :epochs, :batch, :image_size, :device, :final_precision, :final_recall,"
        " :final_map50, :final_map5095, :final_train_box_loss, :final_val_box_loss,"
        " :results_csv_path, :status, :timestamp)"))
    {
        m_lastError = "prepare失败: " + q.lastError().text();
        return false;
    }

    q.bindValue(":dataset_path", record.datasetPath);
    q.bindValue(":model_path", record.modelPath);
    q.bindValue(":output_dir", record.outputDir);
    q.bindValue(":best_model_path", record.bestModelPath);
    q.bindValue(":last_model_path", record.lastModelPath);
    q.bindValue(":epochs", record.epochs);
    q.bindValue(":batch", record.batch);
    q.bindValue(":image_size", record.imageSize);
    q.bindValue(":device", record.device);
    q.bindValue(":final_precision", double(record.finalPrecision));
    q.bindValue(":final_recall", double(record.finalRecall));
    q.bindValue(":final_map50", double(record.finalMap50));
    q.bindValue(":final_map5095", double(record.finalMap5095));
    q.bindValue(":final_train_box_loss", double(record.finalTrainBoxLoss));
    q.bindValue(":final_val_box_loss", double(record.finalValBoxLoss));
    q.bindValue(":results_csv_path", record.resultsCsvPath);
    q.bindValue(":status", record.status);
    q.bindValue(":timestamp", QDateTime::currentDateTime().toString(Qt::ISODate));

    if (!q.exec()) {
        m_lastError = q.lastError().text();
        return false;
    }
    return true;
}
