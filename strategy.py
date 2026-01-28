import sys
import math
import os
import numpy as np
import cv2

# 输入参数：物体名称，深度图像，点云图，从相机坐标到机器人坐标的变换矩阵，物体在图像中的边界框坐标
def getgrasp(Item,depth_map,point_map,baseHcam,xmin,ymin,w,h):    #return (flag,cX,cY,rZ)
    # flag作用：内部：先是用来判断是纵向还是横向抓取，横向分析为1，纵向分析为0
    # 在返回时：0表示纵向抓取，边缘检测失败，使用中间点；1表示使用到了边缘检测；2/3=边缘检测异常
    # flag问题，没有区分很清楚：并没有完全区分0默认抓取和1边缘检测，塑料袋使用中间点的是1，本应该是0；杯子柑橘等使用到边缘检测时有时为0，使用到中间点为1
    flag = 1 #抓取状态标志：0=默认抓取（纵向抓取） 1=横向抓取 2/3=边缘检测异常
    div_num = 6 #将物体分为6个区域进行分析
    up = np.ones(div_num,int)*-1 #每个区域的上边缘，或左边缘，初始值-1表示没有检测到
    down = np.ones(div_num,int)*-1 #每个区域的下边缘，或右边缘,初始值-1表示没有检测到
    div = np.ones(div_num,int)*-1 #每个区域的分割线,初始值-1表示没有检测到
    # 简单问题处理，塑料袋、纸、瓶子
    # 取边界框中心点作为抓取点
    # 宽高比确定抓取方向，宽大于高：垂直抓取（旋转-90°）；宽小于等于高：水平抓取（旋转0°）
    if (Item=='plastic bag' or Item=='paper' ):
        cY = ymin+h/2
        cX = xmin+w/2
        if(w > 0.9*h):
            rZ=-math.pi/2
        else:
            rZ=0
    elif (Item == 'bottle'):
        cY = ymin + h / 2
        cX = xmin + w / 2
        if (w > h):
            rZ = -math.pi / 2
        else:
            rZ = 0
    # 复杂物体处理（杯子、柑橘）
    elif (Item=='cup' or Item=='citrus'):
        maxedge = 15
        if Item=='cup':
            # 杯子需要更大的深度变化阈值
            edge = 15
        else:
            edge = 5
        # 横向分析：物体宽度大于高度
        # 从左到右依次划6条竖线，每个竖线逐一判断上边缘、下边缘
        if (w > h):
            temp = xmin + w / 4
            divline = np.array(int(temp))
            # 分为6个区域，逐一进行判断
            # range(6)则i =0 1 2 3 4 5，
            for i in range(div_num):
                # i = 0 的时候不执行，但是这里divline也没有用到
                if (i > 0):
                    divline = np.append(divline, int(temp))
                temp2 = int(ymin)
                # while是一直都在执行的，i =0 1 2 3 4 5；判断边界，y轴正方向是向下的，x轴正方向是向右的
                while (temp2 <= int(ymin + h)):
                    # depth_map[行，列]行对应的是y轴，列对应的是x轴
                    # 有的时候某些区域无法获得有效的深度值，无效值通常被标记为NaN（Not a number）,用同一列上方相邻元素的深度值进行代替
                    if (str(depth_map[temp2, int(temp)]) == 'nan'):
                        depth_map[temp2, int(temp)] = depth_map[temp2 - 1, int(temp)]
                    # 如果当前点比上方5个像素的点的深度值小，且超过边缘值，说明此时这个点在物体上
                    if (depth_map[temp2, int(temp)] - depth_map[temp2 - 5, int(temp)] < -edge):
                        if (down[i]==-1 and up[i] == -1):
                            # 有可能此时该点已经稍微进入物体内部，回退2个像素可以更精确地定位真实的边缘位置
                            up[i] = temp2 - 2
                            div[i] = int(temp)
                            print('up', depth_map[temp2, int(temp)], depth_map[temp2 - 5, int(temp)])
                            # 如果当前点比上方5个像素的点的深度值小，并且超出了最大的边缘值，则说明最大边缘值无效，需重新赋值
                            if (depth_map[temp2, int(temp)] - depth_map[temp2 - 5, int(temp)]<-maxedge):
                                maxedge = -(depth_map[temp2, int(temp)] - depth_map[temp2 - 5, int(temp)])
                    # 如果当前点的深度值比上方5个像素的深度值大，超过边缘值，则说明此时点在靠近下边缘的位置
                    elif (depth_map[temp2, int(temp)] - depth_map[temp2 - 5, int(temp)] > edge):
                        if (up[i] != -1):
                            # 回退2个像素可以更精确的定位真实的边缘位置
                            down[i] = temp2 - 2
                            div[i] = int(temp)
                            print('down', depth_map[temp2, int(temp)], depth_map[temp2 - 5, int(temp)])
                            if (depth_map[temp2, int(temp)] - depth_map[temp2 - 5, int(temp)]>maxedge):
                                maxedge= depth_map[temp2, int(temp)] - depth_map[temp2 - 5, int(temp)]
                    # 每次循环都加1像素，表示是从上到下进行该分割线的边缘检测
                    temp2 = temp2 + 1
                # 某一个分割线检测边缘完成之后，就开始下一个分割线的边缘检测
                temp = temp + w / 2 / (div_num - 1)
        # 纵向分析，竖直细长形，宽度小于高度
        # 从上到下依次划6条横线，每个横线逐一判断左边缘up、右边缘down
        else:
            # flag赋值为0，表示纵向抓取，竖直细长形，宽度小于高度
            flag = 0
            temp = ymin + h / 4
            divline = np.array(int(temp))
            # 分为6个区域，逐一进行判断
            # range(6)则i =0 1 2 3 4 5
            for i in range(div_num):
                # i = 0 的时候不执行，但是这里divline也没有用到
                if (i > 0):
                    divline = np.append(divline, int(temp))
                temp2 = int(xmin)
                # while是一直都在执行的，i =0 1 2 3 4 5；判断边界，y轴正方向是向下的，x轴正方向是向右的
                while (temp2 <= int(xmin + w)):
                    # depth_map[行，列]行对应的是y轴，列对应的是x轴
                    # 有的时候某些区域无法获得有效的深度值，无效值通常被标记为NaN（Not a number）,用同一行左侧相邻元素的深度值进行代替
                    if (str(depth_map[int(temp), temp2]) == 'nan'):
                        depth_map[int(temp), temp2] = depth_map[int(temp), temp2 - 1]
                    # 如果当前点比左侧5个像素的点的深度值小，且超过边缘值，说明此时这个点在物体上
                    if (depth_map[int(temp), temp2] - depth_map[int(temp), temp2-5] < -edge):
                        if (down[i] == -1 and up[i] == -1):
                            # 有可能此时该点已经稍微进入物体内部，向左回退2个像素可以更精确地定位真实的边缘位置
                            up[i] = temp2 - 2
                            div[i] = int(temp)
                            print('up', depth_map[int(temp), temp2], depth_map[int(temp), temp2 - 5])
                            # 如果当前点比左侧5个像素的点的深度值小，并且超出了最大的边缘值，则说明最大边缘值无效，需重新赋值
                            if (depth_map[int(temp), temp2] - depth_map[int(temp), temp2-5]<-maxedge):
                                maxedge = -(depth_map[int(temp), temp2] - depth_map[int(temp), temp2-5] )
                    # 如果当前点的深度值比左侧5个像素的深度值大，超过边缘值，则说明此时点在靠近右边缘的位置
                    elif (depth_map[int(temp), temp2] - depth_map[int(temp), temp2-5] > edge):
                        if (up[i] != -1):
                            # 回退2个像素可以更精确的定位真实的边缘位置
                            down[i] = temp2 - 2
                            div[i] = int(temp)
                            print('down', depth_map[int(temp), temp2], depth_map[int(temp), temp2 - 5])
                            if (depth_map[int(temp), temp2] - depth_map[int(temp), temp2-5] > maxedge):
                                maxedge = depth_map[int(temp), temp2] - depth_map[int(temp), temp2-5]
                    # 每次循环都加1像素，表示是从左到右进行该分割线的边缘检测
                    temp2 = temp2 + 1
                # 某一个分割线检测边缘完成之后，就开始下一个分割线的边缘检测
                temp = temp + h / 2 / (div_num - 1)
        firup = 0
        firdown = 0
        endup = -1
        enddown = -1
        # 从前往后找第一个非-1的up边缘索引，-1是默认值，不是-1说明检测到了边缘
        while (up[firup] == -1 and firup < div_num / 2):
            firup = firup + 1
        # 从前往后找第一个非-1的down边缘索引
        while (down[firdown] == -1 and firdown < div_num / 2):
            firdown = firdown + 1
        # 从后往前找第一个非-1的up边缘索引
        # 数组的索引值可以是负数，up[-1]代表数组的最后一个元素，up[-2]代表数组的倒数第二个元素
        # div_num=6，数组最大索引5（div_num-1），再减去firup（假设为2，对应-4，endup对应的索引值应在firup右边，），div_num-firup-1=3，即endup大于-3
        while (up[endup] == -1 and endup > -(div_num-firup-1)):
            endup = endup - 1
        # 从后往前找第一个非-1的down边缘索引
        # div_num=6，数组最大索引5（div_num-1），再减去firdown（假设为3，对应-3，endup对应的索引值应在firdown右边，），div_num-firup-1=2，即endup大于-2
        while (down[enddown] == -1 and enddown > -(div_num-firdown-1)):
            enddown = enddown - 1
        # 第一个有效边缘索引：取firup和firdown的最大值，注意是最大值
        # 不代表up[fir]一定不等于-1，有可能各种检测都失败，fir值是累加出来的
        fir = max(firup, firdown)
        # 最后一个有效边缘索引：取endup和enddown的最小值，注意是最小值
        end = min(endup, enddown)
        # flag=1 横向抓取
        if (flag):
            # 边缘检测失败
            if (up[fir] == -1 or up[end] == -1 or down[fir] == -1 or down[end] == -1):
                flag=0
                # 使用中间分割线
                cX = div[int(div_num / 2)]
                # 使用中间区域的中心
                cY = (up[int(div_num / 2)] + down[int(div_num / 2)]) / 2
                return (flag, cX, cY, -math.pi/2)
            # 如果分割线没有正常赋值，说明分割区域都没有成功，或者有效区域中间点上下边界为-1，说明边缘检测失败，则使用边界框中心作为抓取点
            if (div[fir]==-1 or div[end]==-1 or up[int((fir+end+div_num)/2)]==-1 or down[int((fir+end+div_num)/2)]==-1 ):
                cY = ymin + h / 2
                cX = xmin + w / 2
            else:
                # 使用第一个和最后一个有效分割点的中点
                cX = (div[fir] + div[end]) / 2
                # 使用有效区域上下边缘的中点，边缘值0 1 2 3 4 5
                # fir是第一个有效边缘，假设为2
                # end是最后一个有效边缘，假设为-1（对应5，-1+6为5；假设为-2，对应4，-2+6为4）
                # (fir + end + div_num) / 2为有效区域中点
                cY = (up[int((fir + end + div_num) / 2)] + down[int((fir + end + div_num) / 2)]) / 2
                # 如果cX==-1，说明分割线没有赋值，各种检测失败，使用边界框中心作为抓取点，其实上面第2个if判断过了，这里条件重复
                if (cX==-1):
                    cX = xmin + w / 2
                # 如果cY==-1，说明没有检测到上下边缘，各种检测失败，其实上面第2个if判断过了，这里条件重复
                if (cY==-1):
                    cY = ymin + h / 2
            print('cX,xY ', cX, cY)
            print('maxedge:',maxedge)
            # 深度突变过大，maxedge > 50则flag=3，maxedge > 65则flag=2
            if (maxedge > 50):
                return (3, cX, cY, -math.pi / 2)
            elif (maxedge > 65):
                return (2, cX, cY, -math.pi / 2)
            tempX = np.array([])
            tempY = np.array([])
            # end是最后一个有效边缘，假设为-1（对应5，-1+6为5；假设为-2，对应4，-2+6为4）
            for i in range(fir, div_num + end + 1):
                # 计算每个区域上下边缘的中心点坐标
                coincam = point_map[int((up[i] + down[i]) / 2), div[i]]
                coincam[3] = 1# 齐次坐标，坐标转换所必须的，是缩放因子
                # 转换到机器人基座坐标系
                # 矩阵与向量点积运算
                coinbase = np.dot(baseHcam, coincam)
                # 过滤无效点，过滤掉包含NaN的无效点
                if (str(coinbase[0])!='nan' and str(coinbase[1])!='nan'):
                    tempX = np.append(tempX, coinbase[0])
                    tempY = np.append(tempY, coinbase[1])
            print('tempX',tempX)
            print('tempY',tempY)
            # 最小二乘法拟合直线中心轴线趋势，斜率 k = (Σ(xy) - n·x̄·ȳ) / (Σ(x²) - n·x̄²)
            k = (np.sum(tempY * tempX) - len(tempY) * np.mean(tempY) * np.mean(tempX)) / (
                        np.sum(tempX * tempX) - len(tempY) * np.mean(tempX) * np.mean(tempX))
            # 角度计算，math.atan(k) 返回的角度范围是 [-π/2, π/2]
            # K大于0时，减去pi将角度调整到 [-π, -π/2] 范围
            # 这样确保最终角度在 [-π, 0] 范围内
            if (k < 0):
                rZ = math.atan(k)
            else:
                rZ = math.atan(k) - math.pi
            print('rZ',rZ)
        # 纵向抓取，flag=0
        else:
            # 把flag赋值为1
            flag = 1
            # 边缘检测失败
            if (up[fir] == -1 or up[end] == -1 or down[fir] == -1 or down[end] == -1):
                flag = 0
                # 使用中间分割线
                cY = div[int(div_num / 2)]
                # 使用中间区域的中心
                cX = (up[int(div_num / 2)] + down[int(div_num / 2)]) / 2
                return (flag, cX, cY, 0)
            # 如果分割线没有正常赋值，说明分割区域都没有成功，或者有效区域中间点上下边界为-1，说明边缘检测失败，则使用边界框中心作为抓取点
            if (div[fir]==-1 or div[end]==-1 or up[int((fir+end+div_num)/2)]==-1 or down[int((fir+end+div_num)/2)]==-1 ):
                cY = ymin + h / 2
                cX = xmin + w / 2
            else:
                # 使用第一个和最后一个有效分割点的中点
                cY = (div[fir] + div[end]) / 2
                # 使用有效区域上下边缘的中点，边缘值0 1 2 3 4 5
                # fir是第一个有效边缘，假设为2
                # end是最后一个有效边缘，假设为-1（对应5，-1+6为5；假设为-2，对应4，-2+6为4）
                # (fir + end + div_num) / 2为有效区域中点
                cX = (up[int((fir + end + div_num) / 2)] + down[int((fir + end + div_num) / 2)]) / 2
                # 如果cX==-1，说明分割线没有赋值，各种检测失败，使用边界框中心作为抓取点，其实上面第2个if判断过了，这里条件重复
                if (cX==-1):
                    cX = xmin + w / 2
                # 如果cY==-1，说明没有检测到上下边缘，各种检测失败，其实上面第2个if判断过了，这里条件重复
                if (cY==-1):
                    cY = ymin + h / 2
            print('cX,xY ', cX, cY)
            print('maxedge:',maxedge)
            # 深度突变过大，maxedge > 50则flag=3，maxedge > 65则flag=2
            if (maxedge > 50):
                return (3, cX, cY, -math.pi / 2)
            elif (maxedge > 65):
                return (2, cX, cY, -math.pi / 2)
            tempX = np.array([])
            tempY = np.array([])
            # end是最后一个有效边缘，假设为-1（对应5，-1+6为5；假设为-2，对应4，-2+6为4）
            for i in range(fir, div_num + end + 1):
                # 计算每个区域上下边缘的中心点坐标
                coincam = point_map[div[i], int((up[i] + down[i]) / 2)]
                coincam[3] = 1# 齐次坐标，坐标转换所必须的，是缩放因子
                # 转换到机器人基座坐标系
                # 矩阵与向量点积运算
                coinbase = np.dot(baseHcam, coincam)
                # 过滤无效点，过滤掉包含NaN的无效点
                if(str(coinbase[0])!='nan' and str(coinbase[1])!='nan'):
                    tempX = np.append(tempX, coinbase[0])
                    tempY = np.append(tempY, coinbase[1])
            # 最小二乘法拟合直线中心轴线趋势，斜率 k = (Σ(xy) - n·x̄·ȳ) / (Σ(x²) - n·x̄²)
            k = (np.sum(tempY * tempX) - len(tempY) * np.mean(tempY) * np.mean(tempX)) / (
                    np.sum(tempX * tempX) - len(tempY) * np.mean(tempX) * np.mean(tempX))
            # 角度计算，math.atan(k) 返回的角度范围是 [-π/2, π/2]
            # K大于0时，减去pi将角度调整到 [-π, -π/2] 范围
            # 这样确保最终角度在 [-π, 0] 范围内
            if (k < 0):
                rZ = math.atan(k)
            else:
                rZ = math.atan(k) - math.pi
            print('rZ ',rZ)
        print('div,up,down', div, up, down)
        print('fir', fir, 'end', end)
    # 如果不是塑料袋、纸、瓶子、杯子、柑橘等分类，直接返回中间点
    else:
        cY = ymin + h / 2
        cX = xmin + w / 2
        return (0, cX, cY, -math.pi/2)
    # 最后返回值
    return (flag,cX,cY,rZ)





