
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from strategy import getgrasp
import modbus_tk.defines as cst
from modbus_tk import modbus_tcp
import os
import sys
# add python path of PadleDetection to sys.path
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)
import warnings
warnings.filterwarnings('ignore')
import glob
import cv2
import pyzed.sl as sl    #ZED2i camera
import numpy as np
import math
import time
import socket
import json
import ctypes
import tactile_recognition
import matlab
from ctypes import *
from decodedata import decodedata
from sercommunication import Sercommunication
import threading
import datetime
import random
import paddle
# 这些模块都是来自PaddleDetection,这是百度基于PaddlePaddle深度学习框架开发的目标检测工具库
# PaddleDetection 是一个端到端的目标检测开发套件，提供从训练到部署的全流程解决方案
# 配置管理模块,load_config解析YAML配置文件，构建模型结构和训练参数
# merge_config将命令行参数覆盖到配置中，实现灵活的参数调整
from ppdet.core.workspace import load_config, merge_config
# 训练引擎模块
from ppdet.engine import Trainer
# 环境检查模块,check_gpuGPU是否可用  CUDA驱动版本 显存容量 PaddlePaddle的GPU版本
from ppdet.utils.check import check_gpu, check_npu, check_xpu, check_version, check_config
# 命令行接口模块
from ppdet.utils.cli import ArgsParser, merge_args
# 模型轻量化模块
from ppdet.slim import build_slim_model
# 日志系统模块
from ppdet.utils.logger import setup_logger
logger = setup_logger('train')

#gesture definition 手势定义
# 归位手势
eMotionType_HOME = 1
# 准备手势
eMotionType_READY = 2
# 重力补偿手势
eMotionType_GRAVITY_COMP = 3
# 16个关节 AllegroHand有16个自由度
jointnum = 16
# 手部张开的初始角度，16个值，每个值对应一个关节的角度（弧度值）
start_pos=(c_double * jointnum)( -0.10261019060953777,0.7316745685072835,0.029735652123006186,-0.11201908352010093,
                                    -0.0029291836419677738,0.7462317235764568,-0.10047987523356122,0.10624947937683107,
                                    0.0663948292179362,0.7600787735203044,-0.054145515806070965,-0.06186790904398601,
                                    1.29523, 0.27543, -0.24374,-0.02112)
# 手部闭合抓取的目标位置，所有关节角度都调整到抓取状态
grap_9 = (c_double * jointnum)(-0.11512579344340008,1.5751906942533367,0.1794790704260254,-0.19181714697855634,
                                0.0080774458005778,1.5211339415879317,0.3511469844734701,-0.2189786680222575,
                                0.114859504021403,1.4812792914290367,0.3602008248213705,-0.19874067195048017,
                                1.5091509175980635,0.0016376791522217,0.5323935515327963,0.002396604797973633)
# 15度倾斜角
horizontheta = math.pi/12
# 有效手长 = 50mm×cos(15°)
handlength = 50*math.cos(horizontheta)
# 微分增益Kd,Kd增益用于抑制振荡，提高稳定性
set_Gains_kd = (c_double * 16)(50, 50, 55, 40, 50, 50, 55, 40, 50, 50, 55, 40, 100, 100, 50, 40)
# Kp增益决定抓取力度，在后续代码中会乘以force_unit来调整抓取力
# 不同手指的关节增益不同，反映手指的力学特性
kp_unit = np.array([100, 160, 180, 100, 100, 160, 180, 100, 100, 160, 180, 100, 200, 140, 180, 160])
# 相机-机械臂末端变换矩阵
toolHcam = np.array([[0.9997224225736, -0.0150586444581, 0.0181194655197, -67.9928346753286],
                         [0.0149080055133, 0.9998534149768, 0.0084202096693, -124.0658352692683],
                         [-0.0182436064211, -0.0081477473173, 0.9998003725937, -35.3666332794547],
                         [0, 0, 0, 1]])        #The pose of camera trlative to the end of robotic arm
global initfinish
global threadrun
global touchstate
global handstate
initfinish = False
touchstate = 0   #state of sensors，0:no touch，1:touch，2:slip
handstate = 0    #state of hand，0:open，1:grasp，2:move
read_byte_num = 146  #bytes read

#settings of robotic arm
# 连接控制器，建立与机器人控制器的TCP连接
def connectETController(ip, port=8055):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect((ip, port))
        # 连接成功
        return (True, sock)
    except Exception as e:
        sock.close()
        # 连接失败
        return (False, None)
# 断开连接，清理网络连接资源
def disconnectETController(sock):
    if sock:
        sock.close()
        sock = None
    else:
        sock = None
# 核心通信协议
# sock: sock是通信套接字，不是JSON-RPC协议的数据内容；网络连接对象（用于发送数据）
# cmd, params, id: JSON-RPC协议内容（要发送的数据）
def sendCMD(sock, cmd, params=None, id=1):
    if (not params):
        params = []
    else:
        # 转换成JSON字符串的原因，JSON的核心作用，数据序列化，但要防止双重编码
        params = json.dumps(params)
    #JSON-RPC 2.0协议
    # 双重花括号 {{ }} 用于输出单个花括号
    # 反斜杠转义 \" 用于输出双引号
    sendStr = "{{\"method\":\"{0}\",\"params\":{1},\"jsonrpc\":\"2.0\",\"id\":{2}}}".format(cmd, params, id) + "\n"
    try:
        # print(sendStr)
        # 发送命令
        sock.sendall(bytes(sendStr, "utf-8"))

        # 接收响应
        ret = sock.recv(1024)
        jdata = json.loads(str(ret, "utf-8"))

        # 根据返回的JSON结构判断成功/失败
        if ("result" in jdata.keys()):
            return (True, json.loads(jdata["result"]), jdata["id"]) #成功
        elif ("error" in jdata.keys()):
            return (False, jdata["error"], jdata["id"]) #失败
        else:
            return (False, None, None)
    except Exception as e:
        return (False, None, None)
# 同步等待函数wait_stop
def wait_stop():
    while True:
        # 10ms轮询间隔,既保证实时性又不会过度占用CPU
        time.sleep(0.01)
        ret1, result1, id1 = sendCMD(sock, "getRobotState")  # getRobotstate
        if ret1:
            # 0=正常停止状态，4=报警停止状态
            if result1 == 0 or result1 == 4:
                break
        else:
            print("getRobotState failed")
            break


#get image
# 从给定的目录或者文件中获取图片信息，并返回一个图像列表
def get_test_images(infer_dir, infer_img):
    # assert（断言）用于判断一个表达式，在表达式条件为 false 的时候触发异常
    # 表达式为true时，正常继续执行程序
    # infer_img不为空 或者 infer_dir不为空时，表达式为true，继续执行程序
    # infer_img为空 且 infer_dir为空时，表达式为false,报错，infer_img和infer_dir应该被建立
    assert infer_img is not None or infer_dir is not None, \
        "--infer_img or --infer_dir should be set"
    # os.path.isfile()判断一个对象是否是文件，是文件，返回true；不是文件，返回false
    # infer_img是空 或者 infer_img 是一个文件时，表达式为true,继续执行程序
    # infer_img不为空 且 infer_img 不是一个文件时，表达式为false,报错，infer_img不是一个文件
    assert infer_img is None or os.path.isfile(infer_img), \
            "{} is not a file".format(infer_img)
    # os.path.isdir()判断一个对象是否是目录，是目录，返回true；不是目录，返回false
    # infer_dir是空 或者 infer_dir 是一个目录时，表达式为true,继续执行程序
    # infer_dir不是空 且 infer_dir 不是一个目录时，表达式为false,报错，infer_dir不是一个目录
    assert infer_dir is None or os.path.isdir(infer_dir), \
            "{} is not a directory".format(infer_dir)
    # infer_img has a higher priority
    # infer_img 不为空 或者 infer_img 是一个文件时，直接返回该文件的列表
    if infer_img and os.path.isfile(infer_img):
        return [infer_img]
    # 使用集合避免重复
    images = set()
    # 转换为绝对路径
    infer_dir = os.path.abspath(infer_dir)
    # infer_dir 不是一个目录时，报错，infer_dir不是一个目录
    assert os.path.isdir(infer_dir), \
        "infer_dir {} is not a directory".format(infer_dir)
    exts = ['jpg', 'jpeg', 'png', 'bmp']
    # upper() 方法将字符串中的所有小写字母转换为大写字母，并返回新的字符串
    exts += [ext.upper() for ext in exts]
    # 集合.update（）将多个元素添加到当前集合中，如果有重复元素，会自动去重
    # 但其实这里不能避免 image.jpg 和 image.JPG 同时放入集合中
    for ext in exts:
        images.update(glob.glob('{}/*.{}'.format(infer_dir, ext)))
    # 集合转换成列表，访问时支持索引访问，列表有序，列表可以重复；集合无序，集合不能重复
    images = list(images)
    # 列表images的长度大于0，表达式为true，继续执行程序
    assert len(images) > 0, "no image found in {}".format(infer_dir)
    # 提示信息，共找到了多少个照片
    logger.info("Found {} inference images in total.".format(len(images)))
    return images


#initialization of tactile sensors
# 在无接触状态下多次读取传感器数据，采集基准数据
def get_initial_value(com, num):
    # 初始化变量
    hot_film_values_initial = [0, 0, 0, 0, 0,0,0,0]
    # 成功采样计数器
    counter = 0
    for j in range(0, num):
        # com.Read_Size()自定义串口读取方法，不是python内置函数
        recreate = com.Read_Size(read_byte_num)
        # decodedata（） 自定义数据解码函数，不是python内置函数
        # 返回值（布尔状态，8元素列表），分别表示解码成功与否和传感器数值
        decode_right, hotfilm_values= decodedata(recreate)
        # 如果解码成功，逐一相加
        if decode_right:
            hot_film_values_initial[0] += hotfilm_values[0]
            hot_film_values_initial[1] += hotfilm_values[1]
            hot_film_values_initial[2] += hotfilm_values[2]
            hot_film_values_initial[3] += hotfilm_values[3]
            hot_film_values_initial[4] += hotfilm_values[4]
            hot_film_values_initial[5] += hotfilm_values[5]
            hot_film_values_initial[6] += hotfilm_values[6]
            hot_film_values_initial[7] += hotfilm_values[7]
            # 计数器加1
            counter += 1
        # 10ms间隔
        time.sleep(0.01)

    # 计算平均值，消除随机噪声，得到稳定的基准值，为后续的接触检测提供比较基准
    hot_film_values_initial[0] = hot_film_values_initial[0] / counter
    hot_film_values_initial[1] = hot_film_values_initial[1] / counter
    hot_film_values_initial[2] = hot_film_values_initial[2] / counter
    hot_film_values_initial[3] = hot_film_values_initial[3] / counter
    hot_film_values_initial[4] = hot_film_values_initial[4] / counter
    hot_film_values_initial[5] = hot_film_values_initial[5] / counter
    hot_film_values_initial[6] = hot_film_values_initial[6] / counter
    hot_film_values_initial[7] = hot_film_values_initial[7] / counter
    return hot_film_values_initial


#thread of tactile sensors
# 实时触觉数据采集；接触状态检测；滑动检测；物体分类；数据记录
def run2():
    # touchstate:0无接触-1接触/保持-2滑动
    global touchstate
    # handstate：0张开-1抓取-2移动
    global handstate
    # 初始化标志
    global initfinish
    # 线程运行标志
    global threadrun
    # 分类标志
    global sort_flag
    initfinish = False
    threadrun = True
    sort_flag = 0
    # 最大数据记录长度
    max_len = 500
    # 缓冲区是否已满标志
    if_full = False
    # 移动平均的窗口大小
    mean_num = 10
    # 传感器数据历史记录
    hot_film_values_list = []

    ser = Sercommunication("com5", 115200, 0.1)
    ser.Open_Ser()
    if ser.ser.isOpen():
        print("open com success")
    else:
        print("open com failed")
    #  休眠100ms
    time.sleep(0.1)
    #   get base line  获取基准值（无接触状态）
    hot_film_base = get_initial_value(ser, 500)
    print('Initialization complete')
    print('热膜基值：', hot_film_base)
    initfinish = True
    # record_mean：上一次的移动平均值；mean_values当前的移动平均值
    record_mean,mean_values = np.array(hot_film_base), np.array(hot_film_base)
    # 触觉分类模型初始化，基于matlab的触觉分类模型
    sorting_test=tactile_recognition.initialize()

    f = open(r'C:\Users\86152\PycharmProjects\visiontouchsense2\hot_film_values_list.txt', 'a+')
    # .truncate（）用于截断文件；括号中是size，指定为10，则从第10个字符处进行截断
    f.truncate(0)
    f.close()
    while (threadrun):
        # 返回自纪元（1970年1月1日00:00:00 UTC）以来的秒数，通常称为Unix时间戳
        start_time = time.time()
        rec_data = ser.Read_Size(read_byte_num)
        ser.ser.flushInput()
        # hot_film_values进行赋值
        frame_is_right, hot_film_values = decodedata(rec_data)
        if (hot_film_values_list):
            # 阈值分析
            # 通道0，1，2，4，5，6：阈值0.002
            # 通道3：阈值0.0012（更敏感）
            # 通道7：阈值0.002
            if (hot_film_values[0] - hot_film_base[0] > 0.002 or hot_film_values[1] - hot_film_base[1] > 0.002 or hot_film_values[2] - hot_film_base[2] > 0.002 or hot_film_values[4] - hot_film_base[4] > 0.002 or hot_film_values[5] - hot_film_base[5] > 0.002 or hot_film_values[6] - hot_film_base[6] > 0.002) \
                    or (hot_film_values[3] - hot_film_base[3]  > 0.0012 or hot_film_values[7] - hot_film_base[7]  > 0.002):
                # 手部正在抓取
                if (handstate==1):
                    # 手部正常接触
                    touchstate = 1
                    print('grasp successfully!')
                # 手部正在移动
                elif(handstate==2):        #sorting based on tactile senses
                    # 物体分类
                    if sort_flag==4:
                        # 计算相对于基准的变化量
                        dU = np.array(hot_film_values) - np.array(hot_film_base)
                        dU = dU.tolist()
                        # 转换为matlab格式并调用分类模型
                        xin = matlab.double(dU, size=(8, 1))
                        yout = sorting_test.tactile_recognition(xin)
                        # 获取分类结果
                        yout = np.array(yout)
                        sort_flag = yout.argmax()+1
                    # 滑动检测
                    if (hot_film_values[4] - record_mean[4] > 0.00065 or hot_film_values[5] - record_mean[
                        5] > 0.00065 or hot_film_values[6] - record_mean[6] > 0.00065 or hot_film_values[7] -
                            record_mean[7] > 0.00065):
                        # datetime.datetime.now()获取当前日期和时间--2020-04-13 17:09:49.015911
                        # datetime相比于time更方便操作
                        print('slip!', datetime.datetime.now())
                        # 赋值touchstate，为2
                        touchstate = 2
                    else:
                        # 保持状态
                        touchstate = 1
                        print('hold on!', datetime.datetime.now())
            else:
                touchstate = 0
            # 移动平均计算
            record_mean = mean_values
            mean_values = (mean_values * (mean_num - 1) + hot_film_values) / mean_num
        # 将hot_film_values放入hot_film_values_list中
        hot_film_values_list.append(hot_film_values)
        if (if_full):
            # 移除最旧数据
            hot_film_values_list.pop(0)
        else:
            # 如果长度超过限值
            if (len(hot_film_values_list)>=max_len):
                if_full = True

        # print('hot_film_values', hot_film_values)
        # open(路径，a+代表是追加模式)
        f = open(r'C:\Users\86152\PycharmProjects\visiontouchsense2\hot_film_values_list.txt', 'a+')
        # 用于向文件中写入一序列的字符串
        f.writelines(str(hot_film_values) + '\n')
        # 写完必须关闭，要不会占用系统资源
        f.close()


# object detection
# 图像采集；物体检测；坐标转换；位置计算
def check_object(cam, runtime, mat, depth, point_cloud,FLAGS,trainer):
    err = cam.grab(runtime)
    resultflag = 0
    object_list = []
    pos_list = []
    if err == sl.ERROR_CODE.SUCCESS:
        # 获取RGB图像
        cam.retrieve_image(mat, sl.VIEW.LEFT)
        img = mat.get_data()
        # 获取深度图
        cam.retrieve_measure(depth, sl.MEASURE.DEPTH, sl.MEM.CPU)
        depth_map = depth.get_data()
        # 获取点云
        cam.retrieve_measure(point_cloud, sl.MEASURE.XYZBGRA, sl.MEM.CPU)
        point_map = point_cloud.get_data()
        (heigh, width, temp) = img.shape
        # os.path.join（）文件路径合并，每次都使用的是同一个名字进行命名，进行覆盖
        savePath = os.path.join("./demo", "V{:0>3d}.png".format(0))
        # 中心裁剪为正方形
        # 注意这里高度小于宽度，才可以这么操作
        # 第一个维度，高度方向，0-heigh; 第2个维度，宽度方向，起始位置int((width - heigh) / 2)，结束位置int((width + heigh) / 2)，宽度长度也为heigh
        img = img[0:heigh, int((width - heigh) / 2):int((width + heigh) / 2)]
        # 缩放到模型输入尺寸,把图片缩放到你想要的大小
        img = cv2.resize(img, (320, 320))
        # imwrite函数，将我们编辑后的图片矩阵以文件的形式储存起来
        cv2.imwrite(savePath, img)
        # 获取要检测的图像路径列表,优先使用单个图像"./demo/V000.png"
        # 上面自定义的函数,存在目录文件中历史图像干扰的问题
        images = get_test_images(FLAGS.infer_dir, os.path.join("./demo", "V{:0>3d}.png".format(0)))
        # 切片推理模式
        if FLAGS.slice_infer:
            trainer.slice_predict(
                images,
                # 切片大小,将大图像分割成小块
                slice_size=FLAGS.slice_size,
                # 重叠比例,切片之间的重叠比例
                overlap_ratio=FLAGS.overlap_ratio,
                # 结果合并方法,合并多个切片检测结果的方法;其中有一个选项,nms(Non-Maximum Suppression) - 非极大值抑制;去除重复的检测框,只保留置信度最高的那个
                combine_method=FLAGS.combine_method,
                # 匹配阈值 判断2个检测框是否重复的阈值
                match_threshold=FLAGS.match_threshold,
                match_metric=FLAGS.match_metric,  #匹配度量标准
                # 绘制阈值,置信度阈值,如果设置为0.5,只有置信度大于0.5的检测结果才会被保留;过滤到不可靠的结果
                draw_threshold=FLAGS.draw_threshold,
                # 输出目录,检测结果保存目录
                output_dir=FLAGS.output_dir,
                # 是否保存结果
                save_results=FLAGS.save_results,
                # 是否可视化
                visualize=FLAGS.visualize)
        # 普通推理模式
        else:
            # Item:检测到的物体类别列表 Box:对应的边界框列表
            Item, Box = trainer.predict(
                images,
                draw_threshold=FLAGS.draw_threshold,
                output_dir=FLAGS.output_dir,
                save_results=FLAGS.save_results,
                visualize=FLAGS.visualize)
        if (len(Box) > 0):              #Location of items
            # 获取机器人当前位姿
            suc, result, id = sendCMD(sock, "getRobotPose")
            [x, y, z, rx, ry, rz] = result # 位置和欧拉角
            # 分别构建绕X、Y、Z的旋转矩阵
            Rx = np.array([[1, 0, 0],
                           [0, math.cos(rx), -math.sin(rx)],
                           [0, math.sin(rx), math.cos(rx)]])
            Ry = np.array([[math.cos(ry), 0, math.sin(ry)],
                           [0, 1, 0],
                           [-math.sin(ry), 0, math.cos(ry)]])
            Rz = np.array([[math.cos(rz), -math.sin(rz), 0],
                           [math.sin(rz), math.cos(rz), 0],
                           [0, 0, 1]])
            # 组合旋转矩阵：Z-Y-X
            Rot = np.dot(np.dot(Rz, Ry), Rx)
            # 构建齐次变换矩阵
            # 构建相机坐标系到工具的变换矩阵
            baseHtool = np.array([np.append(Rot[0], [x]), np.append(Rot[1], [y]), np.append(Rot[2], [z])])
            baseHtool = np.append(baseHtool, [0, 0, 0, 1])
            baseHtool = baseHtool.reshape(4, 4)
            # 计算工具坐标系,即机械臂末端
            baseHcam = np.dot(baseHtool, toolHcam)
            # 边界框坐标转换,Box是检测物体得到的边界框列表
            for i in range(len(Box)):
                print(Item[i], Box[i])
                (xmin, ymin, w, h) = Box[i]
                # 将检测结果映射回原图像坐标
                # 进行检测的时候是先裁剪成720×720缩放到320×320进行物体检测
                # 定位的时候需要映射回原始图像的坐标来获取准确的3D位置
                # 假设原始图像1280×720,缩放因子=720/320=9/4
                xmin = int(xmin * 9 / 4 + (width - heigh) / 2)
                ymin = int(ymin * 9 / 4)
                w = int(w * 9 / 4)
                h = int(h * 9 / 4)
                cX = int(xmin + w / 2) # 边界框中心X
                cY = int(ymin + h / 2) # 边界框中心Y
                coincam = point_map[cY, cX] # 获取点云中对应点的坐标
                # 如果中心点对应conincam为NaN值：在边界框内随机搜索有效点
                count = 0
                # 最多尝试30次
                while (str(coincam[0]) == 'nan' and count < 30):
                    count += 1
                    # 在5×5像素范围内随机偏移
                    cY += random.randint(-5, 5)
                    cX += random.randint(-5, 5)
                    # 确保不超出边界框
                    if (cY < ymin):
                        cY = int(ymin + 1)
                    if cX < xmin:
                        cX = int(xmin + 1)
                    if cY > ymin + h:
                        cY = int(ymin + h)
                    if cX > xmin + w:
                        cX = int(xmin + w)
                    coincam = point_map[cY, cX]  # 由上一步给出
                # 坐标转换到机器人基座
                if (count < 30): #成功找到有效点
                    coincam[3] = 1 #齐次坐标
                    coinbase = np.dot(baseHcam, coincam) #计算对应的机器人基座坐标
                    print('coinbase', coinbase)
                    # 将物体列表放入object_list中
                    object_list.append(Item[i])
                    # 将物体中心点放入pos_list
                    pos_list.append(coinbase)
                    # 计数,有几个物体
                    resultflag += 1
    return resultflag,object_list,pos_list

# 机器人主运行函数,负责初始化所有硬件,启动整个抓取系统
def run(FLAGS, cfg):
    # 前面通过定义run2函数直接创建thread对象,实时监控触觉传感器数据,
    thread1 = threading.Thread(target=run2)
    #  启动run2线程
    thread1.start()
    # 创建测试模式的训练器
    trainer = Trainer(cfg, mode='test')
    # 加载预训练YOLOv3权重
    trainer.load_weights(cfg.weights)
    # 初始化检测结果存储
    Item=[]
    Box=[]
    # 手部状态（0=张开, 1=抓取, 2=移动）
    global handstate
    # 触觉状态（0 = 无接触, 1 = 接触, 2 = 滑动）
    global touchstate
    # sort_flag：物体分类标志
    global sort_flag
    sort_flag = 0

    # initialization of car
    # 初始化AGV移动平台,函数从modbus_tk 引入
    # host="192.168.71.50"：AGV小车的IP地址
    # port=502：Modbus TCP标准端口号
    master = modbus_tcp.TcpMaster(host="192.168.71.50", port=502)
    # 设置超时,避免程序卡死
    master.set_timeout(0.5)
    # slave=17 从站地址：AGV小车的设备地址
    # function_code=cst.WRITE_SINGLE_COIL 功能码:定义要执行的操作类型
    # starting_address=15 起始地址：要操作的寄存器地址
    # output_value=[1] 输出值：要写入的数据
    Hold_value = master.execute(slave=17, function_code=cst.WRITE_SINGLE_COIL, starting_address=15,
                                output_value=[1])

    # initialization of camera
    print("Camera Running...")
    # 深度测量最小距离设为0,可以测量近距离物体
    init = sl.InitParameters(depth_minimum_distance=0.0)
    # 创建相机对象
    cam = sl.Camera()
    if not cam.is_opened():
        print("Opening ZED Camera...")
    # 打开相机对象
    status = cam.open(init)
    # 相机初始化没有成功,退出程序
    if status != sl.ERROR_CODE.SUCCESS:
        print(repr(status))
        exit()
    runtime = sl.RuntimeParameters()
    # 图像矩阵,函数是ZED相机SDK,是pyzed.sl模块
    # 创建 sl.Mat类的实例,这3个都是用于创建实例的,具体后面存放的信息不一样
    mat = sl.Mat()
    # 深度图矩阵
    depth = sl.Mat()
    # 点云矩阵
    point_cloud = sl.Mat()
    # 相机参数调节,亮度4,避免过曝或过暗
    cam.set_camera_settings(sl.VIDEO_SETTINGS.BRIGHTNESS, 4)
    # 饱和度5：适中色彩饱和度
    cam.set_camera_settings(sl.VIDEO_SETTINGS.SATURATION, 5)
    # 锐度6：较高锐度，便于边缘检测
    cam.set_camera_settings(sl.VIDEO_SETTINGS.SHARPNESS, 6)
    # 增益58：中等增益，平衡噪声和灵敏度
    cam.set_camera_settings(sl.VIDEO_SETTINGS.GAIN, 58)
    # 曝光40：较短曝光，减少运动模糊
    cam.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, 40)
    # 自动白平衡
    cam.set_camera_settings(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE, -1)
    # 对比度4：适中对比度
    cam.set_camera_settings(sl.VIDEO_SETTINGS.CONTRAST, 4)

    # initialization of robotic hand
    # 初始化AllegroHand灵巧手
    # 加载动态链接库,加载AllegroHand的控制库，这是一个C/C++编写的底层控制库
    testdll = cdll.LoadLibrary(r'C:\Users\86152\PycharmProjects\testrobot\Peak Release\myAllegroHand.dll')
    # 可能是指令打印或初始化
    pBHand = testdll.PrintInstruction()
    # 初始化变量和内存
    testdll.InitVarAndMemory()
    # 创建手部控制算法及打开CAN总线通讯
    if (testdll.CreateBHandAlgorithm() and testdll.OpenCAN()):
        print('创造手对象并打开CAN')
        # 设置重力补偿模式:手部关节自动补偿重力影响;保持手部在松弛状态,不会因自重而下垂;为后续的精确抓取控制做准备
        testdll.HandMotionUsePredifinedType(eMotionType_GRAVITY_COMP)

    # initialization of robotic arm
    # 只有在连接成功才进行初始化
    if (conSuc):
        suc, result, id = sendCMD(sock, "getRobotState")
        #检查并清除机器人报警状态
        if (result == 4):
            suc, result, id = sendCMD(sock, "clearAlarm", {"force": 0})
            time.sleep(0.5)
        suc, result, id = sendCMD(sock, "getMotorStatus")
        # 检查并同步电机状态
        if (result == 0):
            suc, result, id = sendCMD(sock, "syncMotorStatus")
            time.sleep(0.5)
        suc, result, id = sendCMD(sock, "getServoStatus")
        # 检查并设置伺服状态
        if (result == 0):
            suc, result, id = sendCMD(sock, "set_servo_status", {"status": 1})
            time.sleep(1)
        # 透明传输状态管理
        suc, result, id = sendCMD(sock, "get_transparent_transmission_state")
        if (result == 1):
            suc, result, id = sendCMD(sock, "tt_clear_servo_joint_buf", {"clear": 0})
        # 等待机器人完全停止
        wait_stop()

    # robot starts to observe and move
    global initfinish
    # 等待触觉传感器线程完成初始化
    while (initfinish == False):
        time.sleep(0.1)
    jointlist = [55]
    for joint1 in jointlist:
        # 8个关节角度的观察位姿，这个位置可能让机器人处于最佳观测角度
        point = [joint1, -95, 88, -140, 94, -2, 0, 0]
        if (conSuc):
            suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 30})
        wait_stop()
        # 调用check_object检测物体
        resultflag, object_list, pos_list = check_object(cam, runtime, mat, depth, point_cloud, FLAGS, trainer)
        # 如果检测到物体，立刻跳出循环
        if (resultflag!=0):
            print(object_list)
            print(pos_list)
            break
    # 选择策略：选择距离机器人基座最近的物体
    if resultflag!=0:
        near_pos = []
        # 4000可能是最大搜索距离
        near_dis = 4000
        for i in range(resultflag):
            pos = pos_list[i]
            if (pos[0]*pos[0]+pos[1]*pos[1]<near_dis*near_dis):
                near_pos = pos
                near_dis = math.sqrt(pos[0]*pos[0]+pos[1]*pos[1])
    print('near_pos:',near_pos)
    time.sleep(1)
    # AGV小车
    master = modbus_tcp.TcpMaster(host="192.168.71.50", port=502)
    master.set_timeout(0.5)
    Hold_value = master.execute(slave=17, function_code=cst.WRITE_SINGLE_COIL, starting_address=15,
                                output_value=[1])
    time.sleep(0.1)
    # 计算需要前进的距离；near_pos[1]物体在机器人Y方向的坐标
    # 700安全距离，避免靠得太近
    forward_unit = near_pos[1] - 700
    print(forward_unit)
    # 调节8个角度的观察位姿
    point = [45, -95, 88, -105, 94, -2, 0, 0]
    if (conSuc):
        suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 25})
    # 以100为单位进行移动，循环次数round(forward_unit/100 * 10)，在0.1s内移动100,但是单位不确定
    for i in range(round(forward_unit/100 * 10)):
        Hold_value = master.execute(slave=17, function_code=cst.WRITE_MULTIPLE_REGISTERS, starting_address=40022,
                                    output_value=[-100, 0, 0])
        time.sleep(0.1)
    wait_stop()
    # 重新检测物体
    resultflag, object_list, pos_list = check_object(cam, runtime, mat, depth, point_cloud, FLAGS, trainer)
    near_pos = []
    # 重新计算最近的物体位置
    if (resultflag != 0):
        print(object_list)
        print(pos_list)
        near_dis = 4000
        # 在检测到的物体列表中逐一判断距离最小值
        for i in range(resultflag):
            pos = pos_list[i]
            if (pos[0] * pos[0] + pos[1] * pos[1] < near_dis * near_dis):
                near_pos = pos
                near_dis = math.sqrt(pos[0] * pos[0] + pos[1] * pos[1])
    if (near_pos != []):
        print('near_pos:', near_pos)  #
        # 最终靠近，移动到抓取位置
        # 100mm的余量是为了机械手臂考虑，机械手臂需要一定的工作空间来调整姿态；如果AGV刚好停在物体正上方，机械臂无法操作
        forward_dis = near_pos[1]+100
        print(forward_dis)
        # 8个关节的角度位置
        point = [-37, -95, 88, -89, 94, -34, 0, 0]
        # 机械手臂移动到对应的关节角度
        # conSuc是机械手臂通讯成功标志位
        if (conSuc):
            suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 30})
        # AGV小车以10mm为单位进行移动
        for i in range(round(forward_dis/100 * 10)):  # 以100mm为单位
            Hold_value = master.execute(slave=17, function_code=cst.WRITE_MULTIPLE_REGISTERS, starting_address=40022,
                                        output_value=[-100, 0, 0])
            time.sleep(0.1)
        wait_stop()
        # 如果创建手部控制算法及打开CAN通讯
        if (testdll.CreateBHandAlgorithm() and testdll.OpenCAN()):
            #移动到起始位置
            testdll.HandMotion(start_pos)
            # 第一步：kp_unit * 1.8；第二步：将计算值转换为元组；第三步：将元组解包到16个变量
            kp1, kp2, kp3, kp4, kp5, kp6, kp7, kp8, kp9, kp10, kp11, kp12, kp13, kp14, kp15, kp16 = tuple(kp_unit * 1.8)
            #  ctypes库 的语法，用于创建C语言兼容的数组；(c_double * 16)表示数组类型；需要与AllegroHand的底层控制库C++库兼容
            # 特殊关节用固定值，增加刚度，前3根手指第一个关节特别加强，第4根手指前2个关节特别加强
            kp_now = (c_double * 16)(1000, kp2, kp3, kp4, 1000, kp6, kp7, kp8, 1000, kp10, kp11, kp12, 2000, 1400, kp15,
                                     kp16)
            # 设置控制增益
            testdll.setGains(kp_now, set_Gains_kd)
            time.sleep(0.1)
        wait_stop()
        while resultflag > 0:      #robot start to clean the desk
            err = cam.grab(runtime)
            if err == sl.ERROR_CODE.SUCCESS:
                # 图像采集和处理
                cam.retrieve_image(mat, sl.VIEW.LEFT)
                img = mat.get_data()
                cam.retrieve_measure(depth, sl.MEASURE.DEPTH, sl.MEM.CPU)
                depth_map = depth.get_data()
                cam.retrieve_measure(point_cloud, sl.MEASURE.XYZBGRA, sl.MEM.CPU)
                point_map = point_cloud.get_data()
                # 图像预处理
                savePath = os.path.join("./demo", "V{:0>3d}.png".format(1))
                (heigh, width, temp) = img.shape
                img = img[0:heigh, int((width - heigh) / 2):int((width + heigh) / 2)]
                img = cv2.resize(img, (320, 320))
                cv2.imwrite(savePath, img)
                # 物体检测
                images = get_test_images(FLAGS.infer_dir, FLAGS.infer_img)
                if FLAGS.slice_infer:
                    trainer.slice_predict(
                        images,
                        slice_size=FLAGS.slice_size,
                        overlap_ratio=FLAGS.overlap_ratio,
                        combine_method=FLAGS.combine_method,
                        match_threshold=FLAGS.match_threshold,
                        match_metric=FLAGS.match_metric,
                        draw_threshold=FLAGS.draw_threshold,
                        output_dir=FLAGS.output_dir,
                        save_results=FLAGS.save_results,
                        visualize=FLAGS.visualize)
                else:
                    Item, Box = trainer.predict(
                        images,
                        draw_threshold=FLAGS.draw_threshold,
                        output_dir=FLAGS.output_dir,
                        save_results=FLAGS.save_results,
                        visualize=FLAGS.visualize)
                resultflag = len(Box)
                print('resultflag:', resultflag)
                # 坐标转换
                if (resultflag > 0):   #location and get grasping strategy
                    suc, result, id = sendCMD(sock, "getRobotPose")
                    [x, y, z, rx, ry, rz] = result
                    Rx = np.array([[1, 0, 0],
                                   [0, math.cos(rx), -math.sin(rx)],
                                   [0, math.sin(rx), math.cos(rx)]])
                    Ry = np.array([[math.cos(ry), 0, math.sin(ry)],
                                   [0, 1, 0],
                                   [-math.sin(ry), 0, math.cos(ry)]])
                    Rz = np.array([[math.cos(rz), -math.sin(rz), 0],
                                   [math.sin(rz), math.cos(rz), 0],
                                   [0, 0, 1]])
                    Rot = np.dot(np.dot(Rz, Ry), Rx)
                    # 构建齐次变换矩阵
                    baseHtool = np.array([np.append(Rot[0], [x]), np.append(Rot[1], [y]), np.append(Rot[2], [z])])
                    baseHtool = np.append(baseHtool, [0, 0, 0, 1])
                    baseHtool = baseHtool.reshape(4, 4)
                    print("baseHtool:", baseHtool)
                    # 计算相机到基座的变换
                    baseHcam = np.dot(baseHtool, toolHcam)
                    # 物体边界框处理
                    for i in range(len(Box)):
                        print(Item[i], Box[i])
                        (xmin, ymin, w, h) = Box[i]
                        xmin = int(xmin * 9 / 4 + (width - heigh) / 2)
                        ymin = int(ymin * 9 / 4)
                        w = int(w * 9 / 4)
                        h = int(h * 9 / 4)
                        # 抓取策略获取
                        (flag, cX, cY, rotZ) = getgrasp(Item[i], depth_map, point_map, baseHcam, xmin, ymin, w, h)  # get strategy
                        if (flag != 0):
                            cX = int(cX)
                            cY = int(cY)
                            coincam = point_map[cY, cX]
                            coincam[3] = 1
                            print('coincam:', coincam)
                            # 转换到基座坐标系
                            coinbase = np.dot(baseHcam, coincam)
                            print('coinbase', coinbase)
                            point = coinbase
                            if (Item[i] == 'cup'):
                                containwater = False
                            # z轴增加300mm，安全高度，在物体上方300mm开始下降
                            point[2] = point[2] + 300
                            tempx = point[0]
                            tempy = point[1]
                            # 移除齐次坐标的w分量
                            point = np.delete(point, [3])
                            print('flag:', flag)
                            # 正常抓取
                            if (flag == 1):
                                # 基于抓取方向rotZ和手长handlength计算预抓取位置
                                # 1.2是安全系数，确保不会碰到物体
                                point[1] = tempy - handlength * math.cos(rotZ) * 1.2
                                point[0] = tempx + handlength * math.sin(rotZ) * 1.2
                                # 最终姿态：[-π/2 - 15°, 0, rotZ]（垂直向下15°倾斜）
                                point = np.append(point, [-math.pi / 2 - horizontheta, 0, rotZ])
                            elif (flag == 2):
                                point[0] = tempx + handlength * 0.35
                                point[1] = tempy - handlength * 2.7
                                point = np.append(point,
                                                  [-math.pi / 180 * 96, math.pi / 180 * 57.6, -math.pi / 180 * 52.5])
                            #   -96°绕X轴旋转，57.6°绕Y轴旋转，-52.5°绕Z轴旋转
                            else:
                                point[0] = tempx + handlength * 0.1
                                point[1] = tempy - handlength * 3.04
                                point = np.append(point,
                                                  [-math.pi / 180 * 127.5, math.pi / 180 * 81.7, -math.pi / 180 * 89])
                            # 将数组或者矩阵转换成列表
                            point = point.tolist()
                            print("point:", point)
                            # 机械手臂移动到对应点
                            if (conSuc):
                                # 逆运动学求解关节角度
                                suc, result_joint, id = sendCMD(sock, "inverseKinematic", {"targetPose": point})
                                print('result_joint', result_joint)
                                time.sleep(0.01)
                                # 以速度40移动到预抓取位置
                                suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": result_joint, "speed": 40})
                                # 等待机械臂完全停止
                                wait_stop()
                                # 不同flag标志下探深度不同；flag2下降300，flag1下降180，其他330
                                if (flag == 2):
                                    point[2] = point[2] - 300
                                elif (flag == 1):
                                    point[2] = point[2] - 180
                                else:
                                    point[2] = point[2] - 330
                                print('height of Z:', point[2])
                                # 再次进行逆运动学求解
                                suc, result_joint, id = sendCMD(sock, "inverseKinematic", {"targetPose": point})
                                # 速度20，较慢，确保精确和安全
                                suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": result_joint, "speed": 20})
                                print('result_joint', result_joint)
                                wait_stop()
                                # 确保手部控制算法和CAN通信正常
                                if (testdll.CreateBHandAlgorithm() and testdll.OpenCAN()):  # grap
                                    time.sleep(0.1)
                                    # 纸张/塑料袋，力系数是3
                                    if (Item[i] == 'paper' or Item[i] == 'plastic bag'):
                                        force_unit = 3
                                    # 杯子，力系数是2.4
                                    elif Item[i] == 'cup':
                                        force_unit = 2.4
                                    # 其他1.6
                                    else:
                                        force_unit = 1.6
                                    # 执行预定义的抓取手势，手势是自己定义的
                                    testdll.HandMotion(grap_9)
                                    kp1, kp2, kp3, kp4, kp5, kp6, kp7, kp8, kp9, kp10, kp11, kp12, kp13, kp14, kp15, kp16 = tuple(
                                        kp_unit * force_unit)
                                    kp_now = (c_double * 16)(2000, kp2, kp3, kp4, 2000, kp6, kp7, kp8, 2000, kp10, kp11,
                                                             kp12, 4000, 2800, kp15, kp16)
                                    testdll.setGains(kp_now, set_Gains_kd)
                                    handstate = 1
                                    time.sleep(1)
                                # 手部进行移动，赋值为2
                                handstate = 2
                                # z轴先抬升50
                                point[2] = point[2] + 50
                                # 逆运动学求解，速度3移动到目标点
                                suc, result_joint, id = sendCMD(sock, "inverseKinematic", {"targetPose": point})
                                suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": result_joint, "speed": 3})
                                # while循环，检测是否滑动，滑动则增大抓握力
                                while True:     #if slip is detected, increase force of grasping
                                    if (touchstate == 2):
                                        # 增大力系数
                                        if (force_unit < 10):
                                            force_unit += 0.2
                                            # 如果是杯子，发生滑动，说明是有水
                                            if (Item[i] == 'cup' and flag == 2):
                                                containwater = True
                                        testdll.HandMotion(grap_9)
                                        kp1, kp2, kp3, kp4, kp5, kp6, kp7, kp8, kp9, kp10, kp11, kp12, kp13, kp14, kp15, kp16 = tuple(
                                            kp_unit * force_unit)
                                        kp_now = (c_double * 16)(2000, kp2, kp3, kp4, 2000, kp6, kp7, kp8, 2000, kp10,
                                                                 kp11, kp12, 4000, 2800, kp15, kp16)
                                        testdll.setGains(kp_now, set_Gains_kd)
                                        print('force:', force_unit)
                                    time.sleep(0.02)
                                    # 循环退出条件，获取机械臂状态
                                    ret1, result1, id1 = sendCMD(sock, "getRobotState")  # getRobotstate
                                    if ret1:
                                        # 如果机械臂到达目标位置（状态0）或者安全停止（状态4）
                                        if result1 == 0 or result1 == 4:
                                            # 如果是纸张，设置分类标志
                                            if Item[i] == 'paper':
                                                sort_flag = 4
                                            break
                                    else:
                                        # 通讯失败则退出循环
                                        print("getRobotState failed")
                                        break
                                # 安全提升150，确保物体完全离开桌面
                                point[2] = point[2] + 150
                                suc, result_joint, id = sendCMD(sock, "inverseKinematic", {"targetPose": point})
                                suc, result, id = sendCMD(sock, "moveByJoint",
                                                          {"targetPos": result_joint, "speed": 10})
                                wait_stop()
                                # 纸张分类等待，4是代表处于等待状态
                                while sort_flag == 4 and Item[i] == 'paper':
                                    time.sleep(0.01)
                                    print('wait')
                                # 1 → 塑料袋：柔软、易变形
                                if (sort_flag == 1):
                                    Item[i] = 'plastic bag'
                                # 2 → 纸巾：柔软但有一定厚度
                                elif sort_flag == 2:
                                    Item[i] = 'napkin'
                                # 3 → A4纸：较硬、平整
                                elif sort_flag == 3:
                                    Item[i] = 'A4'
                                print(Item[i])
                                # 重置分类标志，准备下一次任务
                                sort_flag = 0
                                # 保持抓取状态
                                handstate = 1
                                time.sleep(0.02)
                                # 杯子和牛奶盒
                                if (Item[i] == 'cup' or Item[i] == 'milk box'):
                                    # 如果杯子含水
                                    if (containwater == True):
                                        point = [-101.3, -34, 31.4, -2.1, 161.6, -92.4, 0, 0]
                                        suc, result, id = sendCMD(sock, "moveByJoint",
                                                                  {"targetPos": point, "speed": 15})  # 移动到篮子处
                                        wait_stop()
                                        point = [-80.3, -41, 37.3, -70, 57.2, 10, 0, 0]
                                        suc, result, id = sendCMD(sock, "moveByJoint",
                                                                  {"targetPos": point, "speed": 40})  # 移动到篮子处
                                        wait_stop()
                                        # 减小抓取力，准备释放
                                        force_unit = 2
                                        testdll.HandMotion(grap_9)
                                        kp1, kp2, kp3, kp4, kp5, kp6, kp7, kp8, kp9, kp10, kp11, kp12, kp13, kp14, kp15, kp16 = tuple(
                                            kp_unit * force_unit)
                                        kp_now = (c_double * 16)(2000, kp2, kp3, kp4, 2000, kp6, kp7, kp8, 2000,
                                                                 kp10, kp11, kp12, 4000, 2800, kp15, kp16)
                                        testdll.setGains(kp_now, set_Gains_kd)
                                        # 等待2秒，可能用于倒水
                                        time.sleep(2)
                                    # 最终放置位置
                                    point = [-79, -98, 116, -113, 118, -74.8, 0, 0]
                                # 分类进行放置，每种物体对应不同篮子
                                elif (Item[i] == 'plastic bag' or Item[i] == 'bottle'):
                                    point = [-72.4, -121.4, 132, -109, 117, -67, 0, 0]
                                elif (Item[i] == 'napkin'):
                                    point = [-86, -51, 56, -95.5, 118, -82.7, 0, 0]
                                elif (Item[i] == 'A4' or Item[i] == '纸张'):
                                    point = [-79, -98, 116, -113, 118, -74.8, 0, 0]
                                suc, result, id = sendCMD(sock, "moveByJoint",
                                                          {"targetPos": point, "speed": 35})  # 移动到篮子处
                                wait_stop()
                                # 手部回到起始位置
                                testdll.HandMotion(start_pos)
                                time.sleep(0.5)
                                # 手部状态张开
                                handstate = 0
                                # 返回初始观察位置
                                point = [-37, -95, 88, -89, 94, -34, 0, 0]  # 初始化的末端法兰,关节角度
                                suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 50})
                                wait_stop()
                                break
                            # 机械臂没有正常通讯，报错，则抓取下一个
                            else:
                                print("can not grasp ", Item[i])
                                # 如果最后一个物体都无法抓取，设置resultflag = 0结束任务
                                if (i == len(Item) - 1):
                                    resultflag = 0
                        # flag值为0，不正常，报错，则抓取下一个
                        else:
                            print("can not grasp ", Item[i])
                            if (i == len(Item) - 1):
                                resultflag = 0
                # 检测失败 → 调整相机参数 → 移动到备选观察点 → 重新检测 → AGV靠近物体 → 返回主观察位置
                else:
                    # 相机曝光从40增加到49，改善图像质量，可能因为光线不足导致检测失败
                    cam.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, 49)
                    # 移动到备选观察位置
                    point = [-45, -88, 78.5, -56, 123, -47, 0, 0]
                    suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 20})
                    wait_stop()
                    # 在备选位置重新检测
                    resultflag, object_list, pos_list = check_object(cam, runtime, mat, depth, point_cloud, FLAGS, trainer)
                    # 返回主观察位置，为后续操作提供一致参考系
                    point = [-37, -95, 88, -89, 94, -34, 0, 0]
                    suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 30})
                    near_pos = []
                    # 选择最近物体并计算靠近距离
                    if (resultflag != 0):
                        print(object_list)
                        print(pos_list)
                        near_dis = 4000
                        for i in range(resultflag):
                            pos = pos_list[i]
                            if (pos[0] * pos[0] + pos[1] * pos[1] < near_dis * near_dis):
                                near_pos = pos
                                near_dis = math.sqrt(pos[0] * pos[0] + pos[1] * pos[1])
                    # AGV靠近物体，这样就可以增加下次在主观察位置检查到物体的概率
                    if (near_pos != []):
                        print('near_pos:', near_pos)
                        forward_dis = near_pos[1] + 80
                        if (forward_dis > 0):
                            for i in range(round(forward_dis * 10 /100)):
                                Hold_value = master.execute(slave=17, function_code=cst.WRITE_MULTIPLE_REGISTERS,
                                                            starting_address=40022,
                                                            output_value=[-100, 0, 0])
                                time.sleep(0.1)
                    # 确保回到主观察位置，为下一次检测循环做准备
                    point = [-37, -95, 88, -89, 94, -34, 0, 0]  # 初始化的末端法兰,关节角度
                    suc, result, id = sendCMD(sock, "moveByJoint", {"targetPos": point, "speed": 30})
                    wait_stop()
            else:
                resultflag = 0         #nothing detected, quit
    global threadrun
    # 其他运行线程关闭
    threadrun = False
    # 关闭CAN总线通讯
    testdll.CloseCAN()
    # 销毁机械手控制算法，释放相关资源
    testdll.DestroyBHandAlgorithm()
    # 关闭命令内存映射，清理进程间通信资源
    testdll.closeCmdMemory()
    # 关闭所有OpenCV创建的图像显示窗口
    cv2.destroyAllWindows()
    # 关闭摄像头设备，释放摄像头资源
    cam.close()
    print("\nFINISH")


# settings of object detection
class INput:
    combine_method='nms'
    config='configs/yolov3/yolov3_garbage_coco2.yml'
    # 绘制检测框的置信度阈值
    draw_threshold = 0.5
    # 批量检测的目录（未使用）
    infer_dir = None
    # 要检测的输入图像路径
    infer_img = 'demo/V001.png'
    # 目标匹配度量标准
    match_metric = 'ios'
    # 目标匹配阈值
    match_threshold = 0.6
    # 使用GPU进行推理
    opt={'use_gpu': True}
    # 检测结果输出目录
    output_dir = 'output'
    # 切片重叠比例
    overlap_ratio = [0.25, 0.25]
    # 是否保存检测结果
    save_results = False
    # 是否启用切片检测
    slice_infer = False
    # 切片尺寸
    slice_size = [640, 640]
    # 模型剪枝配置（未使用）
    slim_config = None
    # 是否使用VisualDL（百度可视化工具）
    use_vdl = False
    # VisualDL日志目录
    vdl_log_dir = 'vdl_log_dir/image'
    # 是否可视化检测结果
    visualize = True

def main():
    # 创建配置对象，包含所有用户设置的参数
    FLAGS = INput()
    # 从YAML文件加载基础配置
    cfg = load_config(FLAGS.config)
    # 将命令行/用户参数合并到基础配置中；确保了用户设置的参数优先级高于配置文件中的默认值
    merge_args(cfg, FLAGS)
    # 合并优化选项（如use_gpu）
    merge_config(FLAGS.opt)
    #设置NPU/XPU的默认值（如果不存在的話）
    if 'use_npu' not in cfg:
        cfg.use_npu = False
    if 'use_xpu' not in cfg:
        cfg.use_xpu = False
    # 模型剪枝处理
    if FLAGS.slim_config:
        cfg = build_slim_model(cfg, FLAGS.slim_config, mode='test')
    # 验证配置完整性
    check_config(cfg)
    # 检查GPU可用性
    check_gpu(cfg.use_gpu)
    # 检查NPU（华为昇腾）
    check_npu(cfg.use_npu)
    # 检查XPU（百度昆仑）
    check_xpu(cfg.use_xpu)
    # 检查依赖库版本兼容性
    check_version()
    run(FLAGS, cfg)


if __name__ == '__main__':
    robot_ip = "192.168.1.200"
    conSuc, sock = connectETController(robot_ip)
    main()
