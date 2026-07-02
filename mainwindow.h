#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QLabel>
#include <QLineEdit>
#include <QComboBox>
#include <QMouseEvent>
#include <QMap>
#include <QVector>
#include <QString>
#include <QImage>
#include <QRectF>
#include <QProcess>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QResizeEvent>
#include <QDir>
#include "onnx_inference.h"
#include "detection_db.h"
#include <QTableWidget>
#include <QWidget>
#include <QPainter>
#include <QVariant>
#include <QPolygonF>
#include <QTransform>
#include <QElapsedTimer>
#include <QListWidget>

Q_DECLARE_METATYPE(QVector<ClassStat>)

struct Annotation
{
    int classId;
    qreal x1, y1, x2, y2;
};

struct EditSnapshot
{
    QImage image;
    QVector<Annotation> annotations;
    bool hasModifiedImage = false;
    int selectedAnnoIndex = -1;
};

class CanvasLabel : public QLabel
{
    Q_OBJECT
public:
    explicit CanvasLabel(QWidget *parent = nullptr);

signals:
    void mousePressed(QMouseEvent *event);
    void mouseMoved(QMouseEvent *event);
    void mouseReleased(QMouseEvent *event);
    void mouseDoubleClicked(QMouseEvent *event);

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
};

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    enum class ResizeHandle { None, TopLeft, TopRight, BottomRight, BottomLeft };
    enum class InteractMode { None, Draw, Move, Resize };

    MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private slots:
    // 标注功能
    void applyLabels();
    void selectOutputDir();
    void importSingleImage();
    void importImageDir();
    void splitDataset();
    void openSavedAnnotationDataset();
    void applyDatasetFilter();
    void clearCurrentImageAnnotations();
    void prevImage();
    void nextImage();
    void onCanvasPressed(QMouseEvent *event);
    void onCanvasMoved(QMouseEvent *event);
    void onCanvasReleased(QMouseEvent *event);
    void onCanvasDoubleClicked(QMouseEvent *event);

    // 训练功能
    void selectDatasetDir();
    void selectPython();
    void startTrain();
    void stopTrain();
    void readTrainOutput();
    void onTrainFinished(int exitCode, QProcess::ExitStatus exitStatus);
    
    // 量化导出功能
    void startExport();
    void onExportFinished(int exitCode, QProcess::ExitStatus exitStatus);
    
    // 预测推理功能
    void selectDetectImage();
    void startDetect();
    void onDetectFinished(int exitCode, QProcess::ExitStatus exitStatus);

    // 统计面板
    void refreshStats();

protected:
    void keyPressEvent(QKeyEvent *event) override;
    bool eventFilter(QObject *obj, QEvent *event) override;

private:
    void initUI();
    void initRightPanel();
    QWidget* createDetectPanel();
    QWidget* createExportPanel();
    QWidget* createTrainPanel();
    QWidget* createStatsPanel();
    void loadCurrentImage();
    void updateCanvas();
    void saveAnnotation();
    bool confirmDiscardAnnotations();
    void refreshLabelControls(int selectedClassId = -1);
    void refreshDatasetManagementInfo();
    void refreshAnnotationInfoTable();
    EditSnapshot captureEditSnapshot(const QString &imagePath) const;
    void restoreEditSnapshot(const QString &imagePath, const EditSnapshot &snapshot);
    void pushUndoState(const QString &imagePath);
    void undoEdit();
    void redoEdit();
    QTransform imageToScreenTransform() const;
    QPolygonF getAnnoScreenPolygon(const Annotation& anno) const;
    QRectF getImageScreenRect() const;
    QRectF getImageResizeHandleRect() const;
    QPointF screenToImagePos(QPoint pos);
    QRectF getAnnoScreenRect(const Annotation& anno);
    int hitTest(QPoint pos);
    ResizeHandle hitTestHandle(QPoint pos, int annoIndex);
    void resizeEvent(QResizeEvent *event) override;

private:
    // 标注数据
    QStringList m_imageList;
    QStringList m_allImageList;
    int m_currentIndex = -1;
    QImage m_currentImage;
    QMap<QString, QImage> m_modifiedImages;
    QMap<QString, QVector<Annotation>> m_annoData;
    QMap<QString, QVector<EditSnapshot>> m_undoStacks;
    QMap<QString, QVector<EditSnapshot>> m_redoStacks;
    QMap<int, QString> m_labelMap;
    QString m_outputDir;
    bool m_annotationsDirty = false;

    bool m_drawing = false;
    QPoint m_startPos;
    QRectF m_currentRect;
    qreal m_scale = 1.0;
    qreal m_offsetX = 0.0;  // 图片X轴偏移（修复框位置）
    qreal m_offsetY = 0.0;  // 图片Y轴偏移（修复框位置）
    qreal m_imageZoom = 1.0;
    qreal m_imageRotation = 0.0;
    QPointF m_imagePan = QPointF(0, 0);
    bool m_resizingImage = false;
    QPoint m_imageResizeStartPos;
    qreal m_imageResizeStartZoom = 1.0;
    QImage m_imageResizeStartImage;
    QVector<Annotation> m_imageResizeStartAnnotations;
    bool m_panningImage = false;
    QPoint m_imagePanStartPos;
    QPointF m_imagePanStartOffset;
    QImage m_imagePanStartImage;
    QVector<Annotation> m_imagePanStartAnnotations;
    QElapsedTimer m_canvasMoveThrottle;
    QElapsedTimer m_trainChartRefresh;

    int m_selectedAnnoIndex = -1;
    InteractMode m_interactMode = InteractMode::None;
    ResizeHandle m_currentHandle = ResizeHandle::None;
    QPoint m_lastMousePos;

    CanvasLabel* m_canvas;
    QLabel* m_imageSizeLabel = nullptr;
    QLineEdit* m_labelInput;
    QComboBox* m_labelCombo;
    QListWidget* m_labelList = nullptr;
    QTableWidget* m_annotationInfoTable = nullptr;
    QLabel* m_datasetStatsLabel = nullptr;
    QComboBox* m_datasetFilterCombo = nullptr;
    QLineEdit* m_trainPercentEdit = nullptr;
    QLineEdit* m_valPercentEdit = nullptr;
    QLineEdit* m_testPercentEdit = nullptr;
    QLabel* m_statusLabel;

    // 训练模块
    QProcess* m_trainProcess;
    QLineEdit* m_pythonPathEdit;
    QLineEdit* m_datasetPathEdit;
    QLineEdit* m_trainModelEdit;
    QComboBox* m_trainDeviceCombo;
    QLineEdit* m_epochsEdit;
    QLineEdit* m_batchEdit;
    QLineEdit* m_imgszEdit;
    QPushButton* m_startTrainBtn;
    QPushButton* m_stopTrainBtn;
    QPlainTextEdit* m_trainLogEdit;
    QLabel* m_trainSummaryLabel = nullptr;
    QWidget* m_trainChart = nullptr;

    // 推理模块
    QProcess* m_detectProcess;
    QLineEdit* m_modelPathEdit;
    QLineEdit* m_detectImageEdit;
    QPushButton* m_startDetectBtn;
    QLabel* m_detectResultLabel;
    QTextEdit* m_detectLogEdit;
    YoloInferencer* m_inferencer = nullptr;  // C++ ONNX 推理器
    QString m_loadedModelPath;               // 已加载的模型路径

    // 模型量化导出模块
    QProcess* m_exportProcess;
    QLineEdit* m_exportModelEdit;
    QLineEdit* m_exportDataEdit;
    QLineEdit* m_exportOutputDirEdit = nullptr;
    QComboBox* m_exportFormatCombo;
    class QCheckBox* m_exportInt8Check;
    QPushButton* m_startExportBtn;
    QTextEdit* m_exportLogEdit;
    QLineEdit* m_calibDirEdit = nullptr;
    QWidget* m_calibDirRow = nullptr;
    QString m_pendingExportOnnxPath;

    // 数据库
    DetectionDB m_db;

    // 统计面板控件
    QTableWidget* m_statsTable = nullptr;
    QWidget*      m_barChart   = nullptr;
};

#endif // MAINWINDOW_H
