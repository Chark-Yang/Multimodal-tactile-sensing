
def decodedata(recdata):

    frame_right = False
    #8个热膜传感器数值
    hotfilm_values = [0.0, 0.0, 0.0, 0.0,0.0, 0.0, 0.0, 0.0]
    #4个冷膜传感器数值
    coldfilm_values= [0.0, 0.0, 0.0, 0.0]
    #子节数据转成字符串
    recdata = str(recdata)
    #去除子节标识符，输入的时候b'A123.4567...'，处理后A123.4567...
    recdata = recdata.strip("b").strip("'")

    try:
        # 找到数据帧的起始位置
        frame_start_pos_1 = recdata.index('A')

        frame_right = True
        if (frame_start_pos_1>len(recdata)-3 or frame_start_pos_1<3):
            if(frame_start_pos_1>len(recdata)-3):
                frame_start_pos_1=frame_start_pos_1-len(recdata)
            if(frame_start_pos_1==2):
                #从第4个字符到末尾
                recdata = recdata[frame_start_pos_1+2:]
            else:
                # 切片索引[start,end]出现[3,-1]的情况，虽然有效，但是不建议这么做
                recdata = recdata[frame_start_pos_1+2:frame_start_pos_1 - 2]
        else:
            #将数据重组：
            # 帧头后2位到末尾
            cut1 = recdata[frame_start_pos_1 + 2:]
            # 开头到帧头前2位
            cut2 = recdata[0: frame_start_pos_1 - 2]
            # 拼接成完整数据帧
            recdata = cut1 + cut2
        #print(recdata)
        # 热膜传感器，每个传感器占用8个字符，中间有10个字符的间隔
        hotfilm_values[0] = float(recdata[0:8]) #位置0-7
        hotfilm_values[1] = float(recdata[18:26]) #位置18-25
        hotfilm_values[2] = float(recdata[36:44]) #位置36-43
        hotfilm_values[3] = float(recdata[54:62])
        hotfilm_values[4] = float(recdata[72:80])
        hotfilm_values[5] = float(recdata[90:98])
        hotfilm_values[6] = float(recdata[108:116])
        hotfilm_values[7] = float(recdata[126:134])
        # 冷膜传感器
        coldfilm_values[0]= float(recdata[81:89])
        coldfilm_values[1]= float(recdata[99:107])
        coldfilm_values[2]= float(recdata[117:125])
        coldfilm_values[3]= float(recdata[135:143])


    except Exception as e:
        frame_right = False

    return frame_right, hotfilm_values,coldfilm_values

