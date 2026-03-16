#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2024.1.5),
    on 七月 26, 2024, at 22:55
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
prefs.hardware['audioLib'] = 'ptb'
prefs.hardware['audioLatencyMode'] = '3'
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware
from psychopy.tools import environmenttools
from psychopy.constants import (NOT_STARTED, STARTED, PLAYING, PAUSED,
                                STOPPED, FINISHED, PRESSED, RELEASED, FOREVER, priority)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

import psychopy.iohub as io
from psychopy.hardware import keyboard
import pandas as pd

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2024.1.5'
expName = 'multiple_cue_testing'  # from the Builder filename that created this script
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
    'group':'',
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = (1024, 768)
_loggingLevel = logging.getLevel('warning')
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']
    # override logging level
    _loggingLevel = logging.getLevel(
        prefs.piloting['pilotLoggingLevel']
    )

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog
    dlg = gui.DlgFromDict(
        dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
    )
    if dlg.OK == False:
        core.quit()  # user pressed cancel
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = u'data/%s_%s_%s' % (expInfo['participant'], expName, expInfo['date'])
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version='',
        extraInfo=expInfo, runtimeInfo=None,
        originPath='D:\\multiple-cue-training\\multiple_cue_testing.py',
        savePickle=True, saveWideText=True,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # this outputs to the screen, not a file
    logging.console.setLevel(_loggingLevel)
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log', level=_loggingLevel)
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=0,
            winType='pyglet', allowStencil=False,
            monitor='testMonitor', color=[0,0,0], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height', 
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [0,0,0]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        expInfo['frameRate'] = win._monitorFrameRate
    win.mouseVisible = False
    win.hideMessage()
    # show a visual indicator if we're in piloting mode
    if PILOTING and prefs.piloting['showPilotingIndicator']:
        win.showPilotingIndicator()
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    
    # Setup iohub keyboard
    ioConfig['Keyboard'] = dict(use_keymap='psychopy')
    
    ioSession = '1'
    if 'session' in expInfo:
        ioSession = str(expInfo['session'])
    ioServer = io.launchHubServer(window=win, **ioConfig)
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='iohub'
        )
    if deviceManager.getDevice('welcome_key') is None:
        # initialise welcome_key
        welcome_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='welcome_key',
        )
    if deviceManager.getDevice('test1_key') is None:
        # initialise test1_key
        test1_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test1_key',
        )
    if deviceManager.getDevice('test2_start_key') is None:
        # initialise test2_start_key
        test2_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test2_start_key',
        )
    if deviceManager.getDevice('test2_key') is None:
        # initialise test2_key
        test2_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test2_key',
        )
    if deviceManager.getDevice('test3_start_key') is None:
        # initialise test3_start_key
        test3_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test3_start_key',
        )
    if deviceManager.getDevice('test3_key') is None:
        # initialise test3_key
        test3_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test3_key',
        )
    if deviceManager.getDevice('test4_start_key') is None:
        # initialise test4_start_key
        test4_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test4_start_key',
        )
    if deviceManager.getDevice('test4_key') is None:
        # initialise test4_key
        test4_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='test4_key',
        )
    if deviceManager.getDevice('associative_start_key') is None:
        # initialise associative_start_key
        associative_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='associative_start_key',
        )
    if deviceManager.getDevice('category_key') is None:
        # initialise category_key
        category_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='category_key',
        )
    if deviceManager.getDevice('object_key') is None:
        # initialise object_key
        object_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='object_key',
        )
    if deviceManager.getDevice('end_page_key') is None:
        # initialise end_page_key
        end_page_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='end_page_key',
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], playbackComponents=[]):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    playbackComponents : list, tuple
        List of any components with a `pause` method which need to be paused.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # pause any playback components
    for comp in playbackComponents:
        comp.pause()
    # prevent components from auto-drawing
    win.stashAutoDraw()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='ioHub',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # flip the screen
        win.flip()
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    for comp in playbackComponents:
        comp.play()
    # restore auto-drawn components
    win.retrieveAutoDraw()
    # reset any timers
    for timer in timers:
        timer.reset()


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='ioHub'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation
    
    ## Create dataframe for the 1st part
    df =  pd.read_excel('multiple_cue_test.xlsx')
    types = df['type'].unique()
    print(types)
    num_partitions = 4
    partitions = [pd.DataFrame(columns=df.columns) for _ in range(num_partitions)]

    for t in types:
        type_df = df[df['type'] == t]
        type_df = type_df.sample(frac=1).reset_index(drop=True)  # Shuffle before distribution
        chunk_size = len(type_df) // num_partitions
        print(chunk_size)

        for i in range(num_partitions):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i != num_partitions - 1 else len(type_df)
            partitions[i] = pd.concat([partitions[i], type_df[start_idx:end_idx]], ignore_index=True)
    def controlled_shuffle(df):
        while True:
            df = df.sample(frac=1).reset_index(drop=True)
            consecutive_names = any(df['name'].iloc[i] == df['name'].iloc[i + 1] for i in range(len(df) - 1))
            if not consecutive_names:
                break
        return df

    partitions = [controlled_shuffle(partition) for partition in partitions]
    list_of_dicts = [partition.to_dict(orient='records') for partition in partitions]
    shuffle(list_of_dicts)

    ### set up press_old, press_new positions
    assignments = [
    [((-0.2, -0.3), 'd'), ((0.2, -0.3), 'k')],
    [((0.2, -0.3), 'k'), ((-0.2, -0.3), 'd')]
    ]
    shuffle(assignments)


    
    ### prepare the associative test
    associtive_list = pd.read_csv('scene_object_pairs.csv')
    grouped_object = associtive_list.groupby('target_category')['target'].unique()
    result_dict_object = grouped_object.apply(list).to_dict()

    grouped_category = associtive_list.groupby('set_number')['target_category'].unique()
    result_dict_category = grouped_category.apply(list).to_dict()


    # --- Initialize components for Routine "welcome" ---
    welcome_text = visual.TextStim(win=win, name='welcome_text',
        text="Welcome to the second part of the experiment.\n\nThis part consists of 2 sessions. In the first session, you will see some animate or inanimate object pictures. You need to judge if these object pictures are old, which means that they are associated with scenes in the previous training part of the experiment. Or they are new pictures, that has never shown in the previous part. You will also need to click the scale to indicate your confidence level about your judgement. Some new pictures may feel like old picture, be careful!\n\nThe second session is the associative memory test. You will first see the scenes and try your best to recall the object picture paired with this scene. Then you will need to make a judgment about the category the object belongs to. If your answer is correct, you will move to the next question to select the exact object picture out of 12 candidates. \n\n In these tests, you need to press the key corresponding to the answer you choose. \n\nDo you have any questions?\n\nIf you are ready, please press 'Space' to start the first testing session.",
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    welcome_key = keyboard.Keyboard(deviceName='welcome_key')
    
    # --- Initialize components for Routine "test1" ---
    test1_fix = visual.TextStim(win=win, name='test1_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test1_object = visual.ImageStim(
        win=win,
        name='test1_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    test1_old = visual.TextStim(win=win, name='test1_old',
        text='',
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    test1_new = visual.TextStim(win=win, name='test1_new',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    test1_key = keyboard.Keyboard(deviceName='test1_key')
    
    # --- Initialize components for Routine "test1_confidence" ---
    confidence1 = visual.Slider(win=win, name='confidence1',
        startValue=None, size=(1.0, 0.1), pos=(0, -0.2), units=win.units,
        labels=None, ticks=(1, 2, 3, 4), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=0, readOnly=False)
    confidence1_inst = visual.TextStim(win=win, name='confidence1_inst',
        text='How confidence you are? Please click on the scale. \n1 - not confident all at; 4 - very confident',
        font='Arial',
        pos=(0, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    
    # --- Initialize components for Routine "test1_interval" ---
    test1_interval_blank = visual.TextStim(win=win, name='test1_interval_blank',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "test2_start" ---
    test2_break = visual.TextStim(win=win, name='test2_break',
        text="Now, let's take a 1-min break",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test2_start_inst = visual.TextStim(win=win, name='test2_start_inst',
        text="If you are ready, please press 'Space' to resume the tests. \n\nPlease note that the assignment order of the keys has changed",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    test2_start_key = keyboard.Keyboard(deviceName='test2_start_key')
    
    # --- Initialize components for Routine "test2" ---
    test2_fix = visual.TextStim(win=win, name='test2_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test2_object = visual.ImageStim(
        win=win,
        name='test2_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    test2_old = visual.TextStim(win=win, name='test2_old',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    test2_new = visual.TextStim(win=win, name='test2_new',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    test2_key = keyboard.Keyboard(deviceName='test2_key')
    
    # --- Initialize components for Routine "test2_confidence" ---
    confidence2 = visual.Slider(win=win, name='confidence2',
        startValue=None, size=(1.0, 0.1), pos=(0, -0.2), units=win.units,
        labels=None, ticks=(1, 2, 3, 4), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=0, readOnly=False)
    confidence2_inst = visual.TextStim(win=win, name='confidence2_inst',
        text='How confidence you are? Please click on the scale. \n1 - not confident all at; 4 - very confident',
        font='Arial',
        pos=(0, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    
    # --- Initialize components for Routine "test2_interval" ---
    test2_interval_blank = visual.TextStim(win=win, name='test2_interval_blank',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "test3_start" ---
    test3_break = visual.TextStim(win=win, name='test3_break',
        text="Now, let's take a 1-min break",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test3_start_inst = visual.TextStim(win=win, name='test3_start_inst',
        text="If you are ready, please press 'Space' to resume the test. \n\nPlease note that the assignment order of the keys has changed",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    test3_start_key = keyboard.Keyboard(deviceName='test3_start_key')
    
    # --- Initialize components for Routine "test3" ---
    test3_fix = visual.TextStim(win=win, name='test3_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test3_object = visual.ImageStim(
        win=win,
        name='test3_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    test3_old = visual.TextStim(win=win, name='test3_old',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    test3_new = visual.TextStim(win=win, name='test3_new',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    test3_key = keyboard.Keyboard(deviceName='test3_key')
    
    # --- Initialize components for Routine "test3_confidence" ---
    confidence3 = visual.Slider(win=win, name='confidence3',
        startValue=None, size=(1.0, 0.1), pos=(0, -0.2), units=win.units,
        labels=None, ticks=(1, 2, 3, 4), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=0, readOnly=False)
    confidence3_inst = visual.TextStim(win=win, name='confidence3_inst',
        text='How confidence you are? Please click on the scale. \n1 - not confident all at; 4 - very confident',
        font='Arial',
        pos=(0, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    
    # --- Initialize components for Routine "test3_interval" ---
    test3_interval_blank = visual.TextStim(win=win, name='test3_interval_blank',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "test4_start" ---
    test4_break = visual.TextStim(win=win, name='test4_break',
        text="Now, let's take a 1-min break",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test4_start_inst = visual.TextStim(win=win, name='test4_start_inst',
        text="If you are ready, please press 'Space' to resume the test. \n\n Please note that the assignment order of the keys has changed",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    test4_start_key = keyboard.Keyboard(deviceName='test4_start_key')
    
    # --- Initialize components for Routine "test4" ---
    test4_fix = visual.TextStim(win=win, name='test4_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    test4_object = visual.ImageStim(
        win=win,
        name='test4_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    test4_old = visual.TextStim(win=win, name='test4_old',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    test4_new = visual.TextStim(win=win, name='test4_new',
        text="",
        font='Arial',
        pos=None, height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    test4_key = keyboard.Keyboard(deviceName='test4_key')
    
    # --- Initialize components for Routine "test4_confidence" ---
    confidence4 = visual.Slider(win=win, name='confidence4',
        startValue=None, size=(1.0, 0.1), pos=(0, -0.2), units=win.units,
        labels=None, ticks=(1, 2, 3, 4), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=0, readOnly=False)
    confidence4_inst = visual.TextStim(win=win, name='confidence4_inst',
        text='How confidence you are? Please click on the scale. \n1 - not confident all at; 4 - very confident',
        font='Arial',
        pos=(0, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    
    # --- Initialize components for Routine "test4_interval" ---
    test4_interval_blank = visual.TextStim(win=win, name='test4_interval_blank',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "associative_test_start" ---
    associative_break = visual.TextStim(win=win, name='associative_break',
        text="Now, let's take a 3-min break",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    associative_start_inst = visual.TextStim(win=win, name='associative_start_inst',
        text="In the following session, you will first see a scene picture and then try your best to recall the paired object. You need to choose the category this object belongs to. \nIf your answer is correct, then you need to select the exact picture of this picture out of 6 candidates. \n\nDo you have any questions?\nIf you are ready, please press 'Space' to start",
        font='Arial',
        pos=(0, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    associative_start_key = keyboard.Keyboard(deviceName='associative_start_key')
    
    # --- Initialize components for Routine "category_choice" ---
    category_fix = visual.TextStim(win=win, name='category_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    scene_pic = visual.ImageStim(
        win=win,
        name='scene_pic', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(-0.3, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    category1_text = visual.TextStim(win=win, name='category1_text',
        text='',
        font='Arial',
        pos=(0.3, 0.15), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    category2_text = visual.TextStim(win=win, name='category2_text',
        text='',
        font='Arial',
        pos=(0.3, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    category3_text = visual.TextStim(win=win, name='category3_text',
        text='',
        font='Arial',
        pos=(0.3, -0.15), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    category_key = keyboard.Keyboard(deviceName='category_key')
    
    # --- Initialize components for Routine "object_choice" ---
    object_choice_inst = visual.TextStim(win=win, name='object_choice_inst',
        text='Which one?',
        font='Arial',
        pos=(0, 0.8), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    object1 = visual.ImageStim(
        win=win,
        name='object1', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(-0.4, 0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    object2 = visual.ImageStim(
        win=win,
        name='object2', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    object3 = visual.ImageStim(
        win=win,
        name='object3', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0.4, 0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-3.0)
    object4 = visual.ImageStim(
        win=win,
        name='object4', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(-0.4, -0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-4.0)
    object5 = visual.ImageStim(
        win=win,
        name='object5', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, -0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)
    object6 = visual.ImageStim(
        win=win,
        name='object6', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0.4, -0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-6.0)
    object1_text = visual.TextStim(win=win, name='object1_text',
        text='(1)',
        font='Arial',
        pos=(-0.4, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-7.0);
    object2_text = visual.TextStim(win=win, name='object2_text',
        text='(2)',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-8.0);
    object3_text = visual.TextStim(win=win, name='object3_text',
        text='(3)',
        font='Arial',
        pos=(0.4, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-9.0);
    object4_text = visual.TextStim(win=win, name='object4_text',
        text='(4)',
        font='Arial',
        pos=(-0.4, -0.4), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-10.0);
    object5_text = visual.TextStim(win=win, name='object5_text',
        text='(5)',
        font='Arial',
        pos=(0, -0.4), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-11.0);
    object6_text = visual.TextStim(win=win, name='object6_text',
        text='(6)',
        font='Arial',
        pos=(0.4, -0.4), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-12.0);
    object_key = keyboard.Keyboard(deviceName='object_key')
    
    # --- Initialize components for Routine "associative_interval" ---
    associative_interval_blank = visual.TextStim(win=win, name='associative_interval_blank',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "end_page" ---
    end_inst = visual.TextStim(win=win, name='end_inst',
        text='Please inform the experimenter for further instruction',
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    end_page_key = keyboard.Keyboard(deviceName='end_page_key')
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )
    
    # --- Prepare to start Routine "welcome" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('welcome.started', globalClock.getTime(format='float'))
    # create starting attributes for welcome_key
    welcome_key.keys = []
    welcome_key.rt = []
    _welcome_key_allKeys = []
    # keep track of which components have finished
    welcomeComponents = [welcome_text, welcome_key]
    for thisComponent in welcomeComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "welcome" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *welcome_text* updates
        
        # if welcome_text is starting this frame...
        if welcome_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            welcome_text.frameNStart = frameN  # exact frame index
            welcome_text.tStart = t  # local t and not account for scr refresh
            welcome_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(welcome_text, 'tStartRefresh')  # time at next scr refresh
            # update status
            welcome_text.status = STARTED
            welcome_text.setAutoDraw(True)
        
        # if welcome_text is active this frame...
        if welcome_text.status == STARTED:
            # update params
            pass
        
        # *welcome_key* updates
        
        # if welcome_key is starting this frame...
        if welcome_key.status == NOT_STARTED and t >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            welcome_key.frameNStart = frameN  # exact frame index
            welcome_key.tStart = t  # local t and not account for scr refresh
            welcome_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(welcome_key, 'tStartRefresh')  # time at next scr refresh
            # update status
            welcome_key.status = STARTED
            # keyboard checking is just starting
            welcome_key.clock.reset()  # now t=0
        if welcome_key.status == STARTED:
            theseKeys = welcome_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _welcome_key_allKeys.extend(theseKeys)
            if len(_welcome_key_allKeys):
                welcome_key.keys = _welcome_key_allKeys[-1].name  # just the last key pressed
                welcome_key.rt = _welcome_key_allKeys[-1].rt
                welcome_key.duration = _welcome_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in welcomeComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "welcome" ---
    for thisComponent in welcomeComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('welcome.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "welcome" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    continueRoutine = True
    current_assignment = assignments[0]
    press_old = current_assignment[0][1]
    press_new = current_assignment[1][1]
    press_old_pos = current_assignment[0][0]
    press_new_pos = current_assignment[1][0]

    current_list = list_of_dicts[0]
    test1_trials = data.TrialHandler(current_list,nReps=1.0, method='sequential', 
        extraInfo=expInfo, originPath=-1,
        seed=None, name='test1_trials')
    thisExp.addLoop(test1_trials)  # add the loop to the experiment
    thisTest1_trial = test1_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTest1_trial.rgb)
    if thisTest1_trial != None:
        for paramName in thisTest1_trial:
            globals()[paramName] = thisTest1_trial[paramName]
    
    for thisTest1_trial in test1_trials:
        currentLoop = test1_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisTest1_trial.rgb)
        if thisTest1_trial != None:
            for paramName in thisTest1_trial:
                globals()[paramName] = thisTest1_trial[paramName]
        
        # --- Prepare to start Routine "test1" ---
        # update component parameters for each repeat
        continueRoutine = True
        thisExp.addData('test1.started', globalClock.getTime(format='float'))
        test1_object.setImage("images/" + name + str(suffice) + ".jpg")
        test1_old.text = "Old \n\nPress " + press_old
        test1_old.pos = press_old_pos

        test1_new.text = "New \n\nPress " + press_new
        test1_new.pos = press_new_pos
        # create starting attributes for test1_key
        test1_key.keys = []
        test1_key.rt = []
        _test1_key_allKeys = []

        if correct_response == 'old':
            correct_press = press_old
        if correct_response == 'new':
            correct_press = press_new
        # keep track of which components have finished
        test1Components = [test1_fix, test1_object, test1_old, test1_new, test1_key]
        for thisComponent in test1Components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test1" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test1_fix* updates
            
            # if test1_fix is starting this frame...
            if test1_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test1_fix.frameNStart = frameN  # exact frame index
                test1_fix.tStart = t  # local t and not account for scr refresh
                test1_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test1_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test1_fix.started')
                # update status
                test1_fix.status = STARTED
                test1_fix.setAutoDraw(True)
            
            # if test1_fix is active this frame...
            if test1_fix.status == STARTED:
                # update params
                pass
            
            # if test1_fix is stopping this frame...
            if test1_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test1_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    test1_fix.tStop = t  # not accounting for scr refresh
                    test1_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    test1_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test1_fix.stopped')
                    # update status
                    test1_fix.status = FINISHED
                    test1_fix.setAutoDraw(False)
            
            # *test1_object* updates
            
            # if test1_object is starting this frame...
            if test1_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test1_object.frameNStart = frameN  # exact frame index
                test1_object.tStart = t  # local t and not account for scr refresh
                test1_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test1_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test1_object.started')
                # update status
                test1_object.status = STARTED
                test1_object.setAutoDraw(True)
            
            # if test1_object is active this frame...
            if test1_object.status == STARTED:
                # update params
                pass
            
            # *test1_old* updates
            
            # if test1_old is starting this frame...
            if test1_old.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test1_old.frameNStart = frameN  # exact frame index
                test1_old.tStart = t  # local t and not account for scr refresh
                test1_old.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test1_old, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test1_old.started')
                # update status
                test1_old.status = STARTED
                test1_old.setAutoDraw(True)
            
            # if test1_old is active this frame...
            if test1_old.status == STARTED:
                # update params
                pass
            
            # *test1_new* updates
            
            # if test1_new is starting this frame...
            if test1_new.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test1_new.frameNStart = frameN  # exact frame index
                test1_new.tStart = t  # local t and not account for scr refresh
                test1_new.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test1_new, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test1_new.started')
                # update status
                test1_new.status = STARTED
                test1_new.setAutoDraw(True)
            
            # if test1_new is active this frame...
            if test1_new.status == STARTED:
                # update params
                pass
            
            # *test1_key* updates
            waitOnFlip = False
            
            # if test1_key is starting this frame...
            if test1_key.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test1_key.frameNStart = frameN  # exact frame index
                test1_key.tStart = t  # local t and not account for scr refresh
                test1_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test1_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test1_key.started')
                # update status
                test1_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(test1_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(test1_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if test1_key.status == STARTED and not waitOnFlip:
                theseKeys = test1_key.getKeys(keyList=['d','k'], ignoreKeys=["escape"], waitRelease=False)
                _test1_key_allKeys.extend(theseKeys)
                if len(_test1_key_allKeys):
                    test1_key.keys = _test1_key_allKeys[-1].name  # just the last key pressed
                    test1_key.rt = _test1_key_allKeys[-1].rt
                    test1_key.duration = _test1_key_allKeys[-1].duration
                    # was this correct?
                    if (test1_key.keys == str(correct_press)) or (test1_key.keys == correct_press):
                        test1_key.corr = 1
                    else:
                        test1_key.corr = 0
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test1Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test1" ---
        for thisComponent in test1Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test1.stopped', globalClock.getTime(format='float'))
        # check responses
        if test1_key.keys in ['', [], None]:  # No response was made
            test1_key.keys = None
            # was no response the correct answer?!
            if str(correct_press).lower() == 'none':
               test1_key.corr = 1;  # correct non-response
            else:
               test1_key.corr = 0;  # failed to respond (incorrectly)
        # store data for test1_trials (TrialHandler)
        test1_trials.addData('test1_key.keys',test1_key.keys)
        test1_trials.addData('test1_key.corr', test1_key.corr)
        if test1_key.keys != None:  # we had a response
            test1_trials.addData('test1_key.rt', test1_key.rt)
            test1_trials.addData('test1_key.duration', test1_key.duration)
        # the Routine "test1" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test1_confidence" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test1_confidence.started', globalClock.getTime(format='float'))
        confidence1.reset()
        # keep track of which components have finished
        test1_confidenceComponents = [confidence1, confidence1_inst]
        for thisComponent in test1_confidenceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test1_confidence" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *confidence1* updates
            
            # if confidence1 is starting this frame...
            if confidence1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence1.frameNStart = frameN  # exact frame index
                confidence1.tStart = t  # local t and not account for scr refresh
                confidence1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence1.started')
                # update status
                confidence1.status = STARTED
                confidence1.setAutoDraw(True)
            
            # if confidence1 is active this frame...
            if confidence1.status == STARTED:
                # update params
                pass
            
            # Check confidence1 for response to end Routine
            if confidence1.getRating() is not None and confidence1.status == STARTED:
                continueRoutine = False
            
            # *confidence1_inst* updates
            
            # if confidence1_inst is starting this frame...
            if confidence1_inst.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence1_inst.frameNStart = frameN  # exact frame index
                confidence1_inst.tStart = t  # local t and not account for scr refresh
                confidence1_inst.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence1_inst, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence1_inst.started')
                # update status
                confidence1_inst.status = STARTED
                confidence1_inst.setAutoDraw(True)
            
            # if confidence1_inst is active this frame...
            if confidence1_inst.status == STARTED:
                # update params
                pass
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test1_confidenceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test1_confidence" ---
        for thisComponent in test1_confidenceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test1_confidence.stopped', globalClock.getTime(format='float'))
        test1_trials.addData('confidence1.response', confidence1.getRating())
        test1_trials.addData('confidence1.rt', confidence1.getRT())
        # the Routine "test1_confidence" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test1_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test1_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        test1_intervalComponents = [test1_interval_blank]
        for thisComponent in test1_intervalComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test1_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test1_interval_blank* updates
            
            # if test1_interval_blank is starting this frame...
            if test1_interval_blank.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test1_interval_blank.frameNStart = frameN  # exact frame index
                test1_interval_blank.tStart = t  # local t and not account for scr refresh
                test1_interval_blank.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test1_interval_blank, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test1_interval_blank.started')
                # update status
                test1_interval_blank.status = STARTED
                test1_interval_blank.setAutoDraw(True)
            
            # if test1_interval_blank is active this frame...
            if test1_interval_blank.status == STARTED:
                # update params
                pass
            
            # if test1_interval_blank is stopping this frame...
            if test1_interval_blank.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test1_interval_blank.tStartRefresh + random()*0.5 + 0.75 -frameTolerance:
                    # keep track of stop time/frame for later
                    test1_interval_blank.tStop = t  # not accounting for scr refresh
                    test1_interval_blank.tStopRefresh = tThisFlipGlobal  # on global time
                    test1_interval_blank.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test1_interval_blank.stopped')
                    # update status
                    test1_interval_blank.status = FINISHED
                    test1_interval_blank.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test1_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test1_interval" ---
        for thisComponent in test1_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test1_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "test1_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'test1_trials'
    
    
    # --- Prepare to start Routine "test2_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('test2_start.started', globalClock.getTime(format='float'))
    # create starting attributes for test2_start_key
    test2_start_key.keys = []
    test2_start_key.rt = []
    _test2_start_key_allKeys = []
    # keep track of which components have finished
    test2_startComponents = [test2_break, test2_start_inst, test2_start_key]
    for thisComponent in test2_startComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "test2_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *test2_break* updates
        
        # if test2_break is starting this frame...
        if test2_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            test2_break.frameNStart = frameN  # exact frame index
            test2_break.tStart = t  # local t and not account for scr refresh
            test2_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test2_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test2_break.started')
            # update status
            test2_break.status = STARTED
            test2_break.setAutoDraw(True)
        
        # if test2_break is active this frame...
        if test2_break.status == STARTED:
            # update params
            pass
        
        # if test2_break is stopping this frame...
        if test2_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > test2_break.tStartRefresh + 60-frameTolerance:
                # keep track of stop time/frame for later
                test2_break.tStop = t  # not accounting for scr refresh
                test2_break.tStopRefresh = tThisFlipGlobal  # on global time
                test2_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_break.stopped')
                # update status
                test2_break.status = FINISHED
                test2_break.setAutoDraw(False)
        
        # *test2_start_inst* updates
        
        # if test2_start_inst is starting this frame...
        if test2_start_inst.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            test2_start_inst.frameNStart = frameN  # exact frame index
            test2_start_inst.tStart = t  # local t and not account for scr refresh
            test2_start_inst.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test2_start_inst, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test2_start_inst.started')
            # update status
            test2_start_inst.status = STARTED
            test2_start_inst.setAutoDraw(True)
        
        # if test2_start_inst is active this frame...
        if test2_start_inst.status == STARTED:
            # update params
            pass
        
        # *test2_start_key* updates
        waitOnFlip = False
        
        # if test2_start_key is starting this frame...
        if test2_start_key.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            test2_start_key.frameNStart = frameN  # exact frame index
            test2_start_key.tStart = t  # local t and not account for scr refresh
            test2_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test2_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test2_start_key.started')
            # update status
            test2_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(test2_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(test2_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if test2_start_key.status == STARTED and not waitOnFlip:
            theseKeys = test2_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _test2_start_key_allKeys.extend(theseKeys)
            if len(_test2_start_key_allKeys):
                test2_start_key.keys = _test2_start_key_allKeys[-1].name  # just the last key pressed
                test2_start_key.rt = _test2_start_key_allKeys[-1].rt
                test2_start_key.duration = _test2_start_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in test2_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "test2_start" ---
    for thisComponent in test2_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('test2_start.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "test2_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    continueRoutine = True
    current_assignment = assignments[1]
    press_old = current_assignment[0][1]
    press_new = current_assignment[1][1]
    press_old_pos = current_assignment[0][0]
    press_new_pos = current_assignment[1][0]

    current_list = list_of_dicts[1]

    test2_trials = data.TrialHandler(current_list, nReps=1.0, method='sequential', 
        extraInfo=expInfo, originPath=-1,
        seed=None, name='test2_trials')
    thisExp.addLoop(test2_trials)  # add the loop to the experiment
    thisTest2_trial = test2_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTest2_trial.rgb)
    if thisTest2_trial != None:
        for paramName in thisTest2_trial:
            globals()[paramName] = thisTest2_trial[paramName]
    
    for thisTest2_trial in test2_trials:
        currentLoop = test2_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisTest2_trial.rgb)
        if thisTest2_trial != None:
            for paramName in thisTest2_trial:
                globals()[paramName] = thisTest2_trial[paramName]
        
        # --- Prepare to start Routine "test2" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test2.started', globalClock.getTime(format='float'))
        test2_object.setImage("images/" + name + str(suffice) + ".jpg")
        test2_old.text = "Old \n\nPress " + press_old
        test2_old.pos = press_old_pos
        test2_new.text = "New \n\nPress " + press_new
        test2_new.pos = press_new_pos
        # create starting attributes for test2_key
        test2_key.keys = []
        test2_key.rt = []
        _test2_key_allKeys = []
        if correct_response == 'old':
            correct_press = press_old
        if correct_response == 'new':
            correct_press = press_new
        # keep track of which components have finished
        test2Components = [test2_fix, test2_object, test2_old, test2_new, test2_key]
        for thisComponent in test2Components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test2" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test2_fix* updates
            
            # if test2_fix is starting this frame...
            if test2_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test2_fix.frameNStart = frameN  # exact frame index
                test2_fix.tStart = t  # local t and not account for scr refresh
                test2_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test2_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_fix.started')
                # update status
                test2_fix.status = STARTED
                test2_fix.setAutoDraw(True)
            
            # if test2_fix is active this frame...
            if test2_fix.status == STARTED:
                # update params
                pass
            
            # if test2_fix is stopping this frame...
            if test2_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test2_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    test2_fix.tStop = t  # not accounting for scr refresh
                    test2_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    test2_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test2_fix.stopped')
                    # update status
                    test2_fix.status = FINISHED
                    test2_fix.setAutoDraw(False)
            
            # *test2_object* updates
            
            # if test2_object is starting this frame...
            if test2_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test2_object.frameNStart = frameN  # exact frame index
                test2_object.tStart = t  # local t and not account for scr refresh
                test2_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test2_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_object.started')
                # update status
                test2_object.status = STARTED
                test2_object.setAutoDraw(True)
            
            # if test2_object is active this frame...
            if test2_object.status == STARTED:
                # update params
                pass
            
            # *test2_old* updates
            
            # if test2_old is starting this frame...
            if test2_old.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test2_old.frameNStart = frameN  # exact frame index
                test2_old.tStart = t  # local t and not account for scr refresh
                test2_old.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test2_old, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_old.started')
                # update status
                test2_old.status = STARTED
                test2_old.setAutoDraw(True)
            
            # if test2_old is active this frame...
            if test2_old.status == STARTED:
                # update params
                pass
            
            # *test2_new* updates
            
            # if test2_new is starting this frame...
            if test2_new.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test2_new.frameNStart = frameN  # exact frame index
                test2_new.tStart = t  # local t and not account for scr refresh
                test2_new.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test2_new, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_new.started')
                # update status
                test2_new.status = STARTED
                test2_new.setAutoDraw(True)
            
            # if test2_new is active this frame...
            if test2_new.status == STARTED:
                # update params
                pass
            
            # *test2_key* updates
            waitOnFlip = False
            
            # if test2_key is starting this frame...
            if test2_key.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test2_key.frameNStart = frameN  # exact frame index
                test2_key.tStart = t  # local t and not account for scr refresh
                test2_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test2_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_key.started')
                # update status
                test2_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(test2_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(test2_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if test2_key.status == STARTED and not waitOnFlip:
                theseKeys = test2_key.getKeys(keyList=['d','k'], ignoreKeys=["escape"], waitRelease=False)
                _test2_key_allKeys.extend(theseKeys)
                if len(_test2_key_allKeys):
                    test2_key.keys = _test2_key_allKeys[-1].name  # just the last key pressed
                    test2_key.rt = _test2_key_allKeys[-1].rt
                    test2_key.duration = _test2_key_allKeys[-1].duration
                    # was this correct?
                    if (test2_key.keys == str(correct_press)) or (test2_key.keys == correct_press):
                        test2_key.corr = 1
                    else:
                        test2_key.corr = 0
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test2Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test2" ---
        for thisComponent in test2Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test2.stopped', globalClock.getTime(format='float'))
        # check responses
        if test2_key.keys in ['', [], None]:  # No response was made
            test2_key.keys = None
            # was no response the correct answer?!
            if str(correct_press).lower() == 'none':
               test2_key.corr = 1;  # correct non-response
            else:
               test2_key.corr = 0;  # failed to respond (incorrectly)
        # store data for test2_trials (TrialHandler)
        test2_trials.addData('test2_key.keys',test2_key.keys)
        test2_trials.addData('test2_key.corr', test2_key.corr)
        if test2_key.keys != None:  # we had a response
            test2_trials.addData('test2_key.rt', test2_key.rt)
            test2_trials.addData('test2_key.duration', test2_key.duration)
        # the Routine "test2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test2_confidence" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test2_confidence.started', globalClock.getTime(format='float'))
        confidence2.reset()
        # keep track of which components have finished
        test2_confidenceComponents = [confidence2, confidence2_inst]
        for thisComponent in test2_confidenceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test2_confidence" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *confidence2* updates
            
            # if confidence2 is starting this frame...
            if confidence2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence2.frameNStart = frameN  # exact frame index
                confidence2.tStart = t  # local t and not account for scr refresh
                confidence2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence2.started')
                # update status
                confidence2.status = STARTED
                confidence2.setAutoDraw(True)
            
            # if confidence2 is active this frame...
            if confidence2.status == STARTED:
                # update params
                pass
            
            # Check confidence2 for response to end Routine
            if confidence2.getRating() is not None and confidence2.status == STARTED:
                continueRoutine = False
            
            # *confidence2_inst* updates
            
            # if confidence2_inst is starting this frame...
            if confidence2_inst.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence2_inst.frameNStart = frameN  # exact frame index
                confidence2_inst.tStart = t  # local t and not account for scr refresh
                confidence2_inst.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence2_inst, 'tStartRefresh')  # time at next scr refresh
                # update status
                confidence2_inst.status = STARTED
                confidence2_inst.setAutoDraw(True)
            
            # if confidence2_inst is active this frame...
            if confidence2_inst.status == STARTED:
                # update params
                pass
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test2_confidenceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test2_confidence" ---
        for thisComponent in test2_confidenceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test2_confidence.stopped', globalClock.getTime(format='float'))
        test2_trials.addData('confidence2.response', confidence2.getRating())
        test2_trials.addData('confidence2.rt', confidence2.getRT())
        # the Routine "test2_confidence" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test2_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test2_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        test2_intervalComponents = [test2_interval_blank]
        for thisComponent in test2_intervalComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test2_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test2_interval_blank* updates
            
            # if test2_interval_blank is starting this frame...
            if test2_interval_blank.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test2_interval_blank.frameNStart = frameN  # exact frame index
                test2_interval_blank.tStart = t  # local t and not account for scr refresh
                test2_interval_blank.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test2_interval_blank, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test2_interval_blank.started')
                # update status
                test2_interval_blank.status = STARTED
                test2_interval_blank.setAutoDraw(True)
            
            # if test2_interval_blank is active this frame...
            if test2_interval_blank.status == STARTED:
                # update params
                pass
            
            # if test2_interval_blank is stopping this frame...
            if test2_interval_blank.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test2_interval_blank.tStartRefresh + random()*0.5 + 0.75-frameTolerance:
                    # keep track of stop time/frame for later
                    test2_interval_blank.tStop = t  # not accounting for scr refresh
                    test2_interval_blank.tStopRefresh = tThisFlipGlobal  # on global time
                    test2_interval_blank.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test2_interval_blank.stopped')
                    # update status
                    test2_interval_blank.status = FINISHED
                    test2_interval_blank.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test2_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test2_interval" ---
        for thisComponent in test2_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test2_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "test2_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'test2_trials'
    
    
    # --- Prepare to start Routine "test3_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('test3_start.started', globalClock.getTime(format='float'))
    # create starting attributes for test3_start_key
    test3_start_key.keys = []
    test3_start_key.rt = []
    _test3_start_key_allKeys = []
    # keep track of which components have finished
    test3_startComponents = [test3_break, test3_start_inst, test3_start_key]
    for thisComponent in test3_startComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "test3_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *test3_break* updates
        
        # if test3_break is starting this frame...
        if test3_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            test3_break.frameNStart = frameN  # exact frame index
            test3_break.tStart = t  # local t and not account for scr refresh
            test3_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test3_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test3_break.started')
            # update status
            test3_break.status = STARTED
            test3_break.setAutoDraw(True)
        
        # if test3_break is active this frame...
        if test3_break.status == STARTED:
            # update params
            pass
        
        # if test3_break is stopping this frame...
        if test3_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > test3_break.tStartRefresh + 60-frameTolerance:
                # keep track of stop time/frame for later
                test3_break.tStop = t  # not accounting for scr refresh
                test3_break.tStopRefresh = tThisFlipGlobal  # on global time
                test3_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_break.stopped')
                # update status
                test3_break.status = FINISHED
                test3_break.setAutoDraw(False)
        
        # *test3_start_inst* updates
        
        # if test3_start_inst is starting this frame...
        if test3_start_inst.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            test3_start_inst.frameNStart = frameN  # exact frame index
            test3_start_inst.tStart = t  # local t and not account for scr refresh
            test3_start_inst.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test3_start_inst, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test3_start_inst.started')
            # update status
            test3_start_inst.status = STARTED
            test3_start_inst.setAutoDraw(True)
        
        # if test3_start_inst is active this frame...
        if test3_start_inst.status == STARTED:
            # update params
            pass
        
        # *test3_start_key* updates
        waitOnFlip = False
        
        # if test3_start_key is starting this frame...
        if test3_start_key.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            test3_start_key.frameNStart = frameN  # exact frame index
            test3_start_key.tStart = t  # local t and not account for scr refresh
            test3_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test3_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test3_start_key.started')
            # update status
            test3_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(test3_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(test3_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if test3_start_key.status == STARTED and not waitOnFlip:
            theseKeys = test3_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _test3_start_key_allKeys.extend(theseKeys)
            if len(_test3_start_key_allKeys):
                test3_start_key.keys = _test3_start_key_allKeys[-1].name  # just the last key pressed
                test3_start_key.rt = _test3_start_key_allKeys[-1].rt
                test3_start_key.duration = _test3_start_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in test3_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "test3_start" ---
    for thisComponent in test3_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('test3_start.stopped', globalClock.getTime(format='float'))
    # check responses
    if test3_start_key.keys in ['', [], None]:  # No response was made
        test3_start_key.keys = None
    thisExp.addData('test3_start_key.keys',test3_start_key.keys)
    if test3_start_key.keys != None:  # we had a response
        thisExp.addData('test3_start_key.rt', test3_start_key.rt)
        thisExp.addData('test3_start_key.duration', test3_start_key.duration)
    thisExp.nextEntry()
    # the Routine "test3_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    current_assignment = assignments[0]
    press_old = current_assignment[0][1]
    press_new = current_assignment[1][1]
    press_old_pos = current_assignment[0][0]
    press_new_pos = current_assignment[1][0]

    current_list = list_of_dicts[2]

    test3_trials = data.TrialHandler(current_list, nReps=1.0, method='sequential', 
        extraInfo=expInfo, originPath=-1,
        seed=None, name='test3_trials')
    thisExp.addLoop(test3_trials)  # add the loop to the experiment
    thisTest3_trial = test3_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTest3_trial.rgb)
    if thisTest3_trial != None:
        for paramName in thisTest3_trial:
            globals()[paramName] = thisTest3_trial[paramName]
    
    for thisTest3_trial in test3_trials:
        currentLoop = test3_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisTest3_trial.rgb)
        if thisTest3_trial != None:
            for paramName in thisTest3_trial:
                globals()[paramName] = thisTest3_trial[paramName]
        
        # --- Prepare to start Routine "test3" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test3.started', globalClock.getTime(format='float'))
        # create starting attributes for test3_key
        test3_object.setImage("images/" + name + str(suffice) + ".jpg")
        test3_old.text = "Old \n\nPress " + press_old
        test3_old.pos = press_old_pos

        test3_new.text = "New \n\nPress " + press_new
        test3_new.pos = press_new_pos
        test3_key.keys = []
        test3_key.rt = []
        _test3_key_allKeys = []

        if correct_response == 'old':
            correct_press = press_old
        if correct_response == 'new':
            correct_press = press_new
        # keep track of which components have finished
        test3Components = [test3_fix, test3_object, test3_old, test3_new, test3_key]
        for thisComponent in test3Components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test3" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test3_fix* updates
            
            # if test3_fix is starting this frame...
            if test3_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test3_fix.frameNStart = frameN  # exact frame index
                test3_fix.tStart = t  # local t and not account for scr refresh
                test3_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test3_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_fix.started')
                # update status
                test3_fix.status = STARTED
                test3_fix.setAutoDraw(True)
            
            # if test3_fix is active this frame...
            if test3_fix.status == STARTED:
                # update params
                pass
            
            # if test3_fix is stopping this frame...
            if test3_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test3_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    test3_fix.tStop = t  # not accounting for scr refresh
                    test3_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    test3_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test3_fix.stopped')
                    # update status
                    test3_fix.status = FINISHED
                    test3_fix.setAutoDraw(False)
            
            # *test3_object* updates
            
            # if test3_object is starting this frame...
            if test3_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test3_object.frameNStart = frameN  # exact frame index
                test3_object.tStart = t  # local t and not account for scr refresh
                test3_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test3_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_object.started')
                # update status
                test3_object.status = STARTED
                test3_object.setAutoDraw(True)
            
            # if test3_object is active this frame...
            if test3_object.status == STARTED:
                # update params
                pass
            
            # *test3_old* updates
            
            # if test3_old is starting this frame...
            if test3_old.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test3_old.frameNStart = frameN  # exact frame index
                test3_old.tStart = t  # local t and not account for scr refresh
                test3_old.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test3_old, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_old.started')
                # update status
                test3_old.status = STARTED
                test3_old.setAutoDraw(True)
            
            # if test3_old is active this frame...
            if test3_old.status == STARTED:
                # update params
                pass
            
            # *test3_new* updates
            
            # if test3_new is starting this frame...
            if test3_new.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test3_new.frameNStart = frameN  # exact frame index
                test3_new.tStart = t  # local t and not account for scr refresh
                test3_new.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test3_new, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_new.started')
                # update status
                test3_new.status = STARTED
                test3_new.setAutoDraw(True)
            
            # if test3_new is active this frame...
            if test3_new.status == STARTED:
                # update params
                pass
            
            # *test3_key* updates
            waitOnFlip = False
            
            # if test3_key is starting this frame...
            if test3_key.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test3_key.frameNStart = frameN  # exact frame index
                test3_key.tStart = t  # local t and not account for scr refresh
                test3_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test3_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_key.started')
                # update status
                test3_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(test3_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(test3_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if test3_key.status == STARTED and not waitOnFlip:
                theseKeys = test3_key.getKeys(keyList=['d','k'], ignoreKeys=["escape"], waitRelease=False)
                _test3_key_allKeys.extend(theseKeys)
                if len(_test3_key_allKeys):
                    test3_key.keys = _test3_key_allKeys[-1].name  # just the last key pressed
                    test3_key.rt = _test3_key_allKeys[-1].rt
                    test3_key.duration = _test3_key_allKeys[-1].duration
                    # was this correct?
                    if (test3_key.keys == str(correct_press)) or (test3_key.keys == correct_press):
                        test3_key.corr = 1
                    else:
                        test3_key.corr = 0
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test3Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test3" ---
        for thisComponent in test3Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test3.stopped', globalClock.getTime(format='float'))
        # check responses
        if test3_key.keys in ['', [], None]:  # No response was made
            test3_key.keys = None
            # was no response the correct answer?!
            if str(correct_press).lower() == 'none':
               test3_key.corr = 1;  # correct non-response
            else:
               test3_key.corr = 0;  # failed to respond (incorrectly)
        # store data for test3_trials (TrialHandler)
        test3_trials.addData('test3_key.keys',test3_key.keys)
        test3_trials.addData('test3_key.corr', test3_key.corr)
        if test3_key.keys != None:  # we had a response
            test3_trials.addData('test3_key.rt', test3_key.rt)
            test3_trials.addData('test3_key.duration', test3_key.duration)
        # the Routine "test3" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test3_confidence" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test3_confidence.started', globalClock.getTime(format='float'))
        confidence3.reset()
        # keep track of which components have finished
        test3_confidenceComponents = [confidence3, confidence3_inst]
        for thisComponent in test3_confidenceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test3_confidence" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *confidence3* updates
            
            # if confidence3 is starting this frame...
            if confidence3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence3.frameNStart = frameN  # exact frame index
                confidence3.tStart = t  # local t and not account for scr refresh
                confidence3.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence3, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence3.started')
                # update status
                confidence3.status = STARTED
                confidence3.setAutoDraw(True)
            
            # if confidence3 is active this frame...
            if confidence3.status == STARTED:
                # update params
                pass
            
            # Check confidence3 for response to end Routine
            if confidence3.getRating() is not None and confidence3.status == STARTED:
                continueRoutine = False
            
            # *confidence3_inst* updates
            
            # if confidence3_inst is starting this frame...
            if confidence3_inst.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence3_inst.frameNStart = frameN  # exact frame index
                confidence3_inst.tStart = t  # local t and not account for scr refresh
                confidence3_inst.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence3_inst, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence3_inst.started')
                # update status
                confidence3_inst.status = STARTED
                confidence3_inst.setAutoDraw(True)
            
            # if confidence3_inst is active this frame...
            if confidence3_inst.status == STARTED:
                # update params
                pass
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test3_confidenceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test3_confidence" ---
        for thisComponent in test3_confidenceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test3_confidence.stopped', globalClock.getTime(format='float'))
        test3_trials.addData('confidence3.response', confidence3.getRating())
        test3_trials.addData('confidence3.rt', confidence3.getRT())
        # the Routine "test3_confidence" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test3_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test3_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        test3_intervalComponents = [test3_interval_blank]
        for thisComponent in test3_intervalComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test3_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test3_interval_blank* updates
            
            # if test3_interval_blank is starting this frame...
            if test3_interval_blank.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test3_interval_blank.frameNStart = frameN  # exact frame index
                test3_interval_blank.tStart = t  # local t and not account for scr refresh
                test3_interval_blank.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test3_interval_blank, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test3_interval_blank.started')
                # update status
                test3_interval_blank.status = STARTED
                test3_interval_blank.setAutoDraw(True)
            
            # if test3_interval_blank is active this frame...
            if test3_interval_blank.status == STARTED:
                # update params
                pass
            
            # if test3_interval_blank is stopping this frame...
            if test3_interval_blank.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test3_interval_blank.tStartRefresh + random()*0.5 + 0.75-frameTolerance:
                    # keep track of stop time/frame for later
                    test3_interval_blank.tStop = t  # not accounting for scr refresh
                    test3_interval_blank.tStopRefresh = tThisFlipGlobal  # on global time
                    test3_interval_blank.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test3_interval_blank.stopped')
                    # update status
                    test3_interval_blank.status = FINISHED
                    test3_interval_blank.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test3_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test3_interval" ---
        for thisComponent in test3_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test3_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "test3_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'test3_trials'
    
    
    # --- Prepare to start Routine "test4_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('test4_start.started', globalClock.getTime(format='float'))
    # create starting attributes for test4_start_key
    test4_start_key.keys = []
    test4_start_key.rt = []
    _test4_start_key_allKeys = []
    # keep track of which components have finished
    test4_startComponents = [test4_break, test4_start_inst, test4_start_key]
    for thisComponent in test4_startComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "test4_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *test4_break* updates
        
        # if test4_break is starting this frame...
        if test4_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            test4_break.frameNStart = frameN  # exact frame index
            test4_break.tStart = t  # local t and not account for scr refresh
            test4_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test4_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test4_break.started')
            # update status
            test4_break.status = STARTED
            test4_break.setAutoDraw(True)
        
        # if test4_break is active this frame...
        if test4_break.status == STARTED:
            # update params
            pass
        
        # if test4_break is stopping this frame...
        if test4_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > test4_break.tStartRefresh + 60-frameTolerance:
                # keep track of stop time/frame for later
                test4_break.tStop = t  # not accounting for scr refresh
                test4_break.tStopRefresh = tThisFlipGlobal  # on global time
                test4_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_break.stopped')
                # update status
                test4_break.status = FINISHED
                test4_break.setAutoDraw(False)
        
        # *test4_start_inst* updates
        
        # if test4_start_inst is starting this frame...
        if test4_start_inst.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            test4_start_inst.frameNStart = frameN  # exact frame index
            test4_start_inst.tStart = t  # local t and not account for scr refresh
            test4_start_inst.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test4_start_inst, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test4_start_inst.started')
            # update status
            test4_start_inst.status = STARTED
            test4_start_inst.setAutoDraw(True)
        
        # if test4_start_inst is active this frame...
        if test4_start_inst.status == STARTED:
            # update params
            pass
        
        # *test4_start_key* updates
        waitOnFlip = False
        
        # if test4_start_key is starting this frame...
        if test4_start_key.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            test4_start_key.frameNStart = frameN  # exact frame index
            test4_start_key.tStart = t  # local t and not account for scr refresh
            test4_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(test4_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'test4_start_key.started')
            # update status
            test4_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(test4_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(test4_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if test4_start_key.status == STARTED and not waitOnFlip:
            theseKeys = test4_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _test4_start_key_allKeys.extend(theseKeys)
            if len(_test4_start_key_allKeys):
                test4_start_key.keys = _test4_start_key_allKeys[-1].name  # just the last key pressed
                test4_start_key.rt = _test4_start_key_allKeys[-1].rt
                test4_start_key.duration = _test4_start_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in test4_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "test4_start" ---
    for thisComponent in test4_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('test4_start.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "test4_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    current_assignment = assignments[1]
    press_old = current_assignment[0][1]
    press_new = current_assignment[1][1]
    press_old_pos = current_assignment[0][0]
    press_new_pos = current_assignment[1][0]

    current_list = list_of_dicts[3]


    test4_trials = data.TrialHandler(current_list, nReps=1.0, method='sequential', 
        extraInfo=expInfo, originPath=-1,
        seed=None, name='test4_trials')
    thisExp.addLoop(test4_trials)  # add the loop to the experiment
    thisTest4_trial = test4_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTest4_trial.rgb)
    if thisTest4_trial != None:
        for paramName in thisTest4_trial:
            globals()[paramName] = thisTest4_trial[paramName]
    
    for thisTest4_trial in test4_trials:
        currentLoop = test4_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisTest4_trial.rgb)
        if thisTest4_trial != None:
            for paramName in thisTest4_trial:
                globals()[paramName] = thisTest4_trial[paramName]
        
        # --- Prepare to start Routine "test4" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test4.started', globalClock.getTime(format='float'))
        test4_object.setImage("images/" + name + str(suffice) + ".jpg")
        test4_old.text = "Old \n\nPress " + press_old
        test4_old.pos = press_old_pos

        test4_new.text = "New \n\nPress " + press_new
        test4_new.pos = press_new_pos
        # create starting attributes for test4_key
        test4_key.keys = []
        test4_key.rt = []
        _test4_key_allKeys = []
        if correct_response == 'old':
            correct_press = press_old
        if correct_response == 'new':
            correct_press = press_new
        # keep track of which components have finished
        test4Components = [test4_fix, test4_object, test4_old, test4_new, test4_key]
        for thisComponent in test4Components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test4" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test4_fix* updates
            
            # if test4_fix is starting this frame...
            if test4_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test4_fix.frameNStart = frameN  # exact frame index
                test4_fix.tStart = t  # local t and not account for scr refresh
                test4_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test4_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_fix.started')
                # update status
                test4_fix.status = STARTED
                test4_fix.setAutoDraw(True)
            
            # if test4_fix is active this frame...
            if test4_fix.status == STARTED:
                # update params
                pass
            
            # if test4_fix is stopping this frame...
            if test4_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test4_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    test4_fix.tStop = t  # not accounting for scr refresh
                    test4_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    test4_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test4_fix.stopped')
                    # update status
                    test4_fix.status = FINISHED
                    test4_fix.setAutoDraw(False)
            
            # *test4_object* updates
            
            # if test4_object is starting this frame...
            if test4_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test4_object.frameNStart = frameN  # exact frame index
                test4_object.tStart = t  # local t and not account for scr refresh
                test4_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test4_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_object.started')
                # update status
                test4_object.status = STARTED
                test4_object.setAutoDraw(True)
            
            # if test4_object is active this frame...
            if test4_object.status == STARTED:
                # update params
                pass
            
            # *test4_old* updates
            
            # if test4_old is starting this frame...
            if test4_old.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test4_old.frameNStart = frameN  # exact frame index
                test4_old.tStart = t  # local t and not account for scr refresh
                test4_old.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test4_old, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_old.started')
                # update status
                test4_old.status = STARTED
                test4_old.setAutoDraw(True)
            
            # if test4_old is active this frame...
            if test4_old.status == STARTED:
                # update params
                pass
            
            # *test4_new* updates
            
            # if test4_new is starting this frame...
            if test4_new.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test4_new.frameNStart = frameN  # exact frame index
                test4_new.tStart = t  # local t and not account for scr refresh
                test4_new.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test4_new, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_new.started')
                # update status
                test4_new.status = STARTED
                test4_new.setAutoDraw(True)
            
            # if test4_new is active this frame...
            if test4_new.status == STARTED:
                # update params
                pass
            
            # *test4_key* updates
            waitOnFlip = False
            
            # if test4_key is starting this frame...
            if test4_key.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                test4_key.frameNStart = frameN  # exact frame index
                test4_key.tStart = t  # local t and not account for scr refresh
                test4_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test4_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_key.started')
                # update status
                test4_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(test4_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(test4_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if test4_key.status == STARTED and not waitOnFlip:
                theseKeys = test4_key.getKeys(keyList=['d','k'], ignoreKeys=["escape"], waitRelease=False)
                _test4_key_allKeys.extend(theseKeys)
                if len(_test4_key_allKeys):
                    test4_key.keys = _test4_key_allKeys[-1].name  # just the last key pressed
                    test4_key.rt = _test4_key_allKeys[-1].rt
                    test4_key.duration = _test4_key_allKeys[-1].duration
                    # was this correct?
                    if (test4_key.keys == str(correct_press)) or (test4_key.keys == correct_press):
                        test4_key.corr = 1
                    else:
                        test4_key.corr = 0
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test4Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test4" ---
        for thisComponent in test4Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test4.stopped', globalClock.getTime(format='float'))
        # check responses
        if test4_key.keys in ['', [], None]:  # No response was made
            test4_key.keys = None
            # was no response the correct answer?!
            if str(correct_press).lower() == 'none':
               test4_key.corr = 1;  # correct non-response
            else:
               test4_key.corr = 0;  # failed to respond (incorrectly)
        # store data for test4_trials (TrialHandler)
        test4_trials.addData('test4_key.keys',test4_key.keys)
        test4_trials.addData('test4_key.corr', test4_key.corr)
        if test4_key.keys != None:  # we had a response
            test4_trials.addData('test4_key.rt', test4_key.rt)
            test4_trials.addData('test4_key.duration', test4_key.duration)
        # the Routine "test4" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test4_confidence" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test4_confidence.started', globalClock.getTime(format='float'))
        confidence4.reset()
        # keep track of which components have finished
        test4_confidenceComponents = [confidence4, confidence4_inst]
        for thisComponent in test4_confidenceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test4_confidence" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *confidence4* updates
            
            # if confidence4 is starting this frame...
            if confidence4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence4.frameNStart = frameN  # exact frame index
                confidence4.tStart = t  # local t and not account for scr refresh
                confidence4.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence4, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence4.started')
                # update status
                confidence4.status = STARTED
                confidence4.setAutoDraw(True)
            
            # if confidence4 is active this frame...
            if confidence4.status == STARTED:
                # update params
                pass
            
            # Check confidence4 for response to end Routine
            if confidence4.getRating() is not None and confidence4.status == STARTED:
                continueRoutine = False
            
            # *confidence4_inst* updates
            
            # if confidence4_inst is starting this frame...
            if confidence4_inst.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                confidence4_inst.frameNStart = frameN  # exact frame index
                confidence4_inst.tStart = t  # local t and not account for scr refresh
                confidence4_inst.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(confidence4_inst, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'confidence4_inst.started')
                # update status
                confidence4_inst.status = STARTED
                confidence4_inst.setAutoDraw(True)
            
            # if confidence4_inst is active this frame...
            if confidence4_inst.status == STARTED:
                # update params
                pass
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test4_confidenceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test4_confidence" ---
        for thisComponent in test4_confidenceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test4_confidence.stopped', globalClock.getTime(format='float'))
        test4_trials.addData('confidence4.response', confidence4.getRating())
        test4_trials.addData('confidence4.rt', confidence4.getRT())
        # the Routine "test4_confidence" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "test4_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('test4_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        test4_intervalComponents = [test4_interval_blank]
        for thisComponent in test4_intervalComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "test4_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *test4_interval_blank* updates
            
            # if test4_interval_blank is starting this frame...
            if test4_interval_blank.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                test4_interval_blank.frameNStart = frameN  # exact frame index
                test4_interval_blank.tStart = t  # local t and not account for scr refresh
                test4_interval_blank.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(test4_interval_blank, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'test4_interval_blank.started')
                # update status
                test4_interval_blank.status = STARTED
                test4_interval_blank.setAutoDraw(True)
            
            # if test4_interval_blank is active this frame...
            if test4_interval_blank.status == STARTED:
                # update params
                pass
            
            # if test4_interval_blank is stopping this frame...
            if test4_interval_blank.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > test4_interval_blank.tStartRefresh + random()*0.5 + 0.75-frameTolerance:
                    # keep track of stop time/frame for later
                    test4_interval_blank.tStop = t  # not accounting for scr refresh
                    test4_interval_blank.tStopRefresh = tThisFlipGlobal  # on global time
                    test4_interval_blank.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'test4_interval_blank.stopped')
                    # update status
                    test4_interval_blank.status = FINISHED
                    test4_interval_blank.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in test4_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "test4_interval" ---
        for thisComponent in test4_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('test4_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "test4_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'test4_trials'
    
    
    # --- Prepare to start Routine "associative_test_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('associative_test_start.started', globalClock.getTime(format='float'))
    # create starting attributes for associative_start_key
    associative_start_key.keys = []
    associative_start_key.rt = []
    _associative_start_key_allKeys = []
    # keep track of which components have finished
    associative_test_startComponents = [associative_break, associative_start_inst, associative_start_key]
    for thisComponent in associative_test_startComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "associative_test_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *associative_break* updates
        
        # if associative_break is starting this frame...
        if associative_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            associative_break.frameNStart = frameN  # exact frame index
            associative_break.tStart = t  # local t and not account for scr refresh
            associative_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(associative_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'associative_break.started')
            # update status
            associative_break.status = STARTED
            associative_break.setAutoDraw(True)
        
        # if associative_break is active this frame...
        if associative_break.status == STARTED:
            # update params
            pass
        
        # if associative_break is stopping this frame...
        if associative_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > associative_break.tStartRefresh + 180-frameTolerance:
                # keep track of stop time/frame for later
                associative_break.tStop = t  # not accounting for scr refresh
                associative_break.tStopRefresh = tThisFlipGlobal  # on global time
                associative_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'associative_break.stopped')
                # update status
                associative_break.status = FINISHED
                associative_break.setAutoDraw(False)
        
        # *associative_start_inst* updates
        
        # if associative_start_inst is starting this frame...
        if associative_start_inst.status == NOT_STARTED and tThisFlip >= 180-frameTolerance:
            # keep track of start time/frame for later
            associative_start_inst.frameNStart = frameN  # exact frame index
            associative_start_inst.tStart = t  # local t and not account for scr refresh
            associative_start_inst.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(associative_start_inst, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'associative_start_inst.started')
            # update status
            associative_start_inst.status = STARTED
            associative_start_inst.setAutoDraw(True)
        
        # if associative_start_inst is active this frame...
        if associative_start_inst.status == STARTED:
            # update params
            pass
        
        # *associative_start_key* updates
        waitOnFlip = False
        
        # if associative_start_key is starting this frame...
        if associative_start_key.status == NOT_STARTED and tThisFlip >= 180-frameTolerance:
            # keep track of start time/frame for later
            associative_start_key.frameNStart = frameN  # exact frame index
            associative_start_key.tStart = t  # local t and not account for scr refresh
            associative_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(associative_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'associative_start_key.started')
            # update status
            associative_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(associative_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(associative_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if associative_start_key.status == STARTED and not waitOnFlip:
            theseKeys = associative_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _associative_start_key_allKeys.extend(theseKeys)
            if len(_associative_start_key_allKeys):
                associative_start_key.keys = _associative_start_key_allKeys[-1].name  # just the last key pressed
                associative_start_key.rt = _associative_start_key_allKeys[-1].rt
                associative_start_key.duration = _associative_start_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in associative_test_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "associative_test_start" ---
    for thisComponent in associative_test_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('associative_test_start.stopped', globalClock.getTime(format='float'))
    # check responses
    if associative_start_key.keys in ['', [], None]:  # No response was made
        associative_start_key.keys = None
    thisExp.addData('associative_start_key.keys',associative_start_key.keys)
    if associative_start_key.keys != None:  # we had a response
        thisExp.addData('associative_start_key.rt', associative_start_key.rt)
        thisExp.addData('associative_start_key.duration', associative_start_key.duration)
    thisExp.nextEntry()
    # the Routine "associative_test_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    trial_List = data.importConditions('scene_object_pairs.csv')
    associative_trials = data.TrialHandler(trial_List, nReps=1.0, method='random', 
        extraInfo=expInfo, originPath=-1, seed=None, name='associative_trials')
    thisExp.addLoop(associative_trials)  # add the loop to the experiment
    thisAssociative_trial = associative_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisAssociative_trial.rgb)
    if thisAssociative_trial != None:
        for paramName in thisAssociative_trial:
            globals()[paramName] = thisAssociative_trial[paramName]
    
    for thisAssociative_trial in associative_trials:
        currentLoop = associative_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisAssociative_trial.rgb)
        if thisAssociative_trial != None:
            for paramName in thisAssociative_trial:
                globals()[paramName] = thisAssociative_trial[paramName]
        
        # --- Prepare to start Routine "category_choice" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('category_choice.started', globalClock.getTime(format='float'))
        scene_pic.setImage("images/" + landscape + '.jpg')
        current_category = target_category
        current_category_list = result_dict_category[set_number]
        shuffle(current_category_list)
        
        if current_category_list[0] == 'instrument':
            category1_text.setText("(1). " + "musical instrument")
        else:
            category1_text.setText("(1). " + current_category_list[0])

        if current_category_list[1] == 'instrument':
            category2_text.setText("(2). " + "musical instrument")
        else:
            category2_text.setText("(2). " + current_category_list[1])

        if current_category_list[2] == 'instrument':
            category3_text.setText("(3). " + "musical instrument")
        else:
            category3_text.setText("(3). " + current_category_list[2])

        correct_press = str(current_category_list.index(current_category) + 1) 
        # create starting attributes for category_key
        category_key.keys = []
        category_key.rt = []
        _category_key_allKeys = []
        # keep track of which components have finished
        category_choiceComponents = [category_fix, scene_pic, category1_text, category2_text, category3_text, category_key]
        for thisComponent in category_choiceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "category_choice" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *category_fix* updates
            
            # if category_fix is starting this frame...
            if category_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                category_fix.frameNStart = frameN  # exact frame index
                category_fix.tStart = t  # local t and not account for scr refresh
                category_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(category_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'category_fix.started')
                # update status
                category_fix.status = STARTED
                category_fix.setAutoDraw(True)
            
            # if category_fix is active this frame...
            if category_fix.status == STARTED:
                # update params
                pass
            
            # if category_fix is stopping this frame...
            if category_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > category_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    category_fix.tStop = t  # not accounting for scr refresh
                    category_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    category_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'category_fix.stopped')
                    # update status
                    category_fix.status = FINISHED
                    category_fix.setAutoDraw(False)
            
            # *scene_pic* updates
            
            # if scene_pic is starting this frame...
            if scene_pic.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                scene_pic.frameNStart = frameN  # exact frame index
                scene_pic.tStart = t  # local t and not account for scr refresh
                scene_pic.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(scene_pic, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'scene_pic.started')
                # update status
                scene_pic.status = STARTED
                scene_pic.setAutoDraw(True)
            
            # if scene_pic is active this frame...
            if scene_pic.status == STARTED:
                # update params
                pass
            
            # *category1_text* updates
            
            # if category1_text is starting this frame...
            if category1_text.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                category1_text.frameNStart = frameN  # exact frame index
                category1_text.tStart = t  # local t and not account for scr refresh
                category1_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(category1_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'category1_text.started')
                # update status
                category1_text.status = STARTED
                category1_text.setAutoDraw(True)
            
            # if category1_text is active this frame...
            if category1_text.status == STARTED:
                # update params
                pass
            
            # *category2_text* updates
            
            # if category2_text is starting this frame...
            if category2_text.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                category2_text.frameNStart = frameN  # exact frame index
                category2_text.tStart = t  # local t and not account for scr refresh
                category2_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(category2_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'category2_text.started')
                # update status
                category2_text.status = STARTED
                category2_text.setAutoDraw(True)
            
            # if category2_text is active this frame...
            if category2_text.status == STARTED:
                # update params
                pass
            
            # *category3_text* updates
            
            # if category3_text is starting this frame...
            if category3_text.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                category3_text.frameNStart = frameN  # exact frame index
                category3_text.tStart = t  # local t and not account for scr refresh
                category3_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(category3_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'category3_text.started')
                # update status
                category3_text.status = STARTED
                category3_text.setAutoDraw(True)
            
            # if category3_text is active this frame...
            if category3_text.status == STARTED:
                # update params
                pass
            
            # *category_key* updates
            waitOnFlip = False
            
            # if category_key is starting this frame...
            if category_key.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                category_key.frameNStart = frameN  # exact frame index
                category_key.tStart = t  # local t and not account for scr refresh
                category_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(category_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'category_key.started')
                # update status
                category_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(category_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(category_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if category_key.status == STARTED and not waitOnFlip:
                theseKeys = category_key.getKeys(keyList=['1','2','3'], ignoreKeys=["escape"], waitRelease=False)
                _category_key_allKeys.extend(theseKeys)
                if len(_category_key_allKeys):
                    category_key.keys = _category_key_allKeys[-1].name  # just the last key pressed
                    category_key.rt = _category_key_allKeys[-1].rt
                    category_key.duration = _category_key_allKeys[-1].duration
                    # was this correct?
                    if (category_key.keys == str(correct_press)) or (category_key.keys == correct_press):
                        category_key.corr = 1
                    else:
                        category_key.corr = 0
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in category_choiceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "category_choice" ---
        for thisComponent in category_choiceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('category_choice.stopped', globalClock.getTime(format='float'))
        # check responses
        if category_key.keys in ['', [], None]:  # No response was made
            category_key.keys = None
            # was no response the correct answer?!
            if str(correct_press).lower() == 'none':
               category_key.corr = 1;  # correct non-response
            else:
               category_key.corr = 0;  # failed to respond (incorrectly)
        # store data for associative_trials (TrialHandler)
        associative_trials.addData('category_key.keys',category_key.keys)
        associative_trials.addData('category_key.corr', category_key.corr)
        if category_key.keys != None:  # we had a response
            associative_trials.addData('category_key.rt', category_key.rt)
            associative_trials.addData('category_key.duration', category_key.duration)
        # the Routine "category_choice" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "object_choice" ---
        if category_key.corr ==1:
            continueRoutine = True
        else:
            continueRoutine = False
        # update component parameters for each repeat
        current_object = target
        current_object_list = result_dict_object[target_category]
        shuffle(current_object_list)

        thisExp.addData('object_choice.started', globalClock.getTime(format='float'))
        object1.setImage("images/" + current_object_list[0] + '1.jpg')
        object2.setImage("images/" + current_object_list[1] + '1.jpg')
        object3.setImage("images/" + current_object_list[2] + '1.jpg')
        object4.setImage("images/" + current_object_list[3] + '1.jpg')
        object5.setImage("images/" + current_object_list[4] + '1.jpg')
        object6.setImage("images/" + current_object_list[5] + '1.jpg')

        correct_press = str(current_object_list.index(current_object) + 1)
        # create starting attributes for object_key
        object_key.keys = []
        object_key.rt = []
        _object_key_allKeys = []
        # keep track of which components have finished
        object_choiceComponents = [object_choice_inst, object1, object2, object3, object4, object5, object6, object1_text, object2_text, object3_text, object4_text, object5_text, object6_text, object_key]
        for thisComponent in object_choiceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "object_choice" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *object_choice_inst* updates
            
            # if object_choice_inst is starting this frame...
            if object_choice_inst.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object_choice_inst.frameNStart = frameN  # exact frame index
                object_choice_inst.tStart = t  # local t and not account for scr refresh
                object_choice_inst.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object_choice_inst, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object_choice_inst.started')
                # update status
                object_choice_inst.status = STARTED
                object_choice_inst.setAutoDraw(True)
            
            # if object_choice_inst is active this frame...
            if object_choice_inst.status == STARTED:
                # update params
                pass
            
            # *object1* updates
            
            # if object1 is starting this frame...
            if object1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object1.frameNStart = frameN  # exact frame index
                object1.tStart = t  # local t and not account for scr refresh
                object1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object1.started')
                # update status
                object1.status = STARTED
                object1.setAutoDraw(True)
            
            # if object1 is active this frame...
            if object1.status == STARTED:
                # update params
                pass
            
            # *object2* updates
            
            # if object2 is starting this frame...
            if object2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object2.frameNStart = frameN  # exact frame index
                object2.tStart = t  # local t and not account for scr refresh
                object2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object2.started')
                # update status
                object2.status = STARTED
                object2.setAutoDraw(True)
            
            # if object2 is active this frame...
            if object2.status == STARTED:
                # update params
                pass
            
            # *object3* updates
            
            # if object3 is starting this frame...
            if object3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object3.frameNStart = frameN  # exact frame index
                object3.tStart = t  # local t and not account for scr refresh
                object3.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object3, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object3.started')
                # update status
                object3.status = STARTED
                object3.setAutoDraw(True)
            
            # if object3 is active this frame...
            if object3.status == STARTED:
                # update params
                pass
            
            # *object4* updates
            
            # if object4 is starting this frame...
            if object4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object4.frameNStart = frameN  # exact frame index
                object4.tStart = t  # local t and not account for scr refresh
                object4.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object4, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object4.started')
                # update status
                object4.status = STARTED
                object4.setAutoDraw(True)
            
            # if object4 is active this frame...
            if object4.status == STARTED:
                # update params
                pass
            
            # *object5* updates
            
            # if object5 is starting this frame...
            if object5.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object5.frameNStart = frameN  # exact frame index
                object5.tStart = t  # local t and not account for scr refresh
                object5.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object5, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object5.started')
                # update status
                object5.status = STARTED
                object5.setAutoDraw(True)
            
            # if object5 is active this frame...
            if object5.status == STARTED:
                # update params
                pass
            
            # *object6* updates
            
            # if object6 is starting this frame...
            if object6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object6.frameNStart = frameN  # exact frame index
                object6.tStart = t  # local t and not account for scr refresh
                object6.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object6, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object6.started')
                # update status
                object6.status = STARTED
                object6.setAutoDraw(True)
            
            # if object6 is active this frame...
            if object6.status == STARTED:
                # update params
                pass
            
            # *object1_text* updates
            
            # if object1_text is starting this frame...
            if object1_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object1_text.frameNStart = frameN  # exact frame index
                object1_text.tStart = t  # local t and not account for scr refresh
                object1_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object1_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object1_text.started')
                # update status
                object1_text.status = STARTED
                object1_text.setAutoDraw(True)
            
            # if object1_text is active this frame...
            if object1_text.status == STARTED:
                # update params
                pass
            
            # *object2_text* updates
            
            # if object2_text is starting this frame...
            if object2_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object2_text.frameNStart = frameN  # exact frame index
                object2_text.tStart = t  # local t and not account for scr refresh
                object2_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object2_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object2_text.started')
                # update status
                object2_text.status = STARTED
                object2_text.setAutoDraw(True)
            
            # if object2_text is active this frame...
            if object2_text.status == STARTED:
                # update params
                pass
            
            # *object3_text* updates
            
            # if object3_text is starting this frame...
            if object3_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object3_text.frameNStart = frameN  # exact frame index
                object3_text.tStart = t  # local t and not account for scr refresh
                object3_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object3_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object3_text.started')
                # update status
                object3_text.status = STARTED
                object3_text.setAutoDraw(True)
            
            # if object3_text is active this frame...
            if object3_text.status == STARTED:
                # update params
                pass
            
            # *object4_text* updates
            
            # if object4_text is starting this frame...
            if object4_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object4_text.frameNStart = frameN  # exact frame index
                object4_text.tStart = t  # local t and not account for scr refresh
                object4_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object4_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object4_text.started')
                # update status
                object4_text.status = STARTED
                object4_text.setAutoDraw(True)
            
            # if object4_text is active this frame...
            if object4_text.status == STARTED:
                # update params
                pass
            
            # *object5_text* updates
            
            # if object5_text is starting this frame...
            if object5_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object5_text.frameNStart = frameN  # exact frame index
                object5_text.tStart = t  # local t and not account for scr refresh
                object5_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object5_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object5_text.started')
                # update status
                object5_text.status = STARTED
                object5_text.setAutoDraw(True)
            
            # if object5_text is active this frame...
            if object5_text.status == STARTED:
                # update params
                pass
            
            # *object6_text* updates
            
            # if object6_text is starting this frame...
            if object6_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object6_text.frameNStart = frameN  # exact frame index
                object6_text.tStart = t  # local t and not account for scr refresh
                object6_text.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object6_text, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object6_text.started')
                # update status
                object6_text.status = STARTED
                object6_text.setAutoDraw(True)
            
            # if object6_text is active this frame...
            if object6_text.status == STARTED:
                # update params
                pass
            
            # *object_key* updates
            waitOnFlip = False
            
            # if object_key is starting this frame...
            if object_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object_key.frameNStart = frameN  # exact frame index
                object_key.tStart = t  # local t and not account for scr refresh
                object_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object_key.started')
                # update status
                object_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(object_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(object_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if object_key.status == STARTED and not waitOnFlip:
                theseKeys = object_key.getKeys(keyList=['1','2','3','4','5','6'], ignoreKeys=["escape"], waitRelease=False)
                _object_key_allKeys.extend(theseKeys)
                if len(_object_key_allKeys):
                    object_key.keys = _object_key_allKeys[-1].name  # just the last key pressed
                    object_key.rt = _object_key_allKeys[-1].rt
                    object_key.duration = _object_key_allKeys[-1].duration
                    # was this correct?
                    if (object_key.keys == str(correct_press)) or (object_key.keys == correct_press):
                        object_key.corr = 1
                    else:
                        object_key.corr = 0
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in object_choiceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "object_choice" ---
        for thisComponent in object_choiceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('object_choice.stopped', globalClock.getTime(format='float'))
        # check responses
        if object_key.keys in ['', [], None]:  # No response was made
            object_key.keys = None
            # was no response the correct answer?!
            if str(correct_press).lower() == 'none':
               object_key.corr = 1;  # correct non-response
            else:
               object_key.corr = 0;  # failed to respond (incorrectly)
        # store data for associative_trials (TrialHandler)
        associative_trials.addData('object_key.keys',object_key.keys)
        associative_trials.addData('object_key.corr', object_key.corr)
        if object_key.keys != None:  # we had a response
            associative_trials.addData('object_key.rt', object_key.rt)
            associative_trials.addData('object_key.duration', object_key.duration)
        # the Routine "object_choice" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "associative_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('associative_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        associative_intervalComponents = [associative_interval_blank]
        for thisComponent in associative_intervalComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "associative_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *associative_interval_blank* updates
            
            # if associative_interval_blank is starting this frame...
            if associative_interval_blank.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                associative_interval_blank.frameNStart = frameN  # exact frame index
                associative_interval_blank.tStart = t  # local t and not account for scr refresh
                associative_interval_blank.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(associative_interval_blank, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'associative_interval_blank.started')
                # update status
                associative_interval_blank.status = STARTED
                associative_interval_blank.setAutoDraw(True)
            
            # if associative_interval_blank is active this frame...
            if associative_interval_blank.status == STARTED:
                # update params
                pass
            
            # if associative_interval_blank is stopping this frame...
            if associative_interval_blank.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > associative_interval_blank.tStartRefresh + random()*0.5 + 0.75-frameTolerance:
                    # keep track of stop time/frame for later
                    associative_interval_blank.tStop = t  # not accounting for scr refresh
                    associative_interval_blank.tStopRefresh = tThisFlipGlobal  # on global time
                    associative_interval_blank.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'associative_interval_blank.stopped')
                    # update status
                    associative_interval_blank.status = FINISHED
                    associative_interval_blank.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in associative_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "associative_interval" ---
        for thisComponent in associative_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('associative_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "associative_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'associative_trials'
    
    
    # --- Prepare to start Routine "end_page" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('end_page.started', globalClock.getTime(format='float'))
    # create starting attributes for end_page_key
    end_page_key.keys = []
    end_page_key.rt = []
    _end_page_key_allKeys = []
    # keep track of which components have finished
    end_pageComponents = [end_inst, end_page_key]
    for thisComponent in end_pageComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "end_page" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *end_inst* updates
        
        # if end_inst is starting this frame...
        if end_inst.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            end_inst.frameNStart = frameN  # exact frame index
            end_inst.tStart = t  # local t and not account for scr refresh
            end_inst.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(end_inst, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'end_inst.started')
            # update status
            end_inst.status = STARTED
            end_inst.setAutoDraw(True)
        
        # if end_inst is active this frame...
        if end_inst.status == STARTED:
            # update params
            pass
        
        # *end_page_key* updates
        waitOnFlip = False
        
        # if end_page_key is starting this frame...
        if end_page_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            end_page_key.frameNStart = frameN  # exact frame index
            end_page_key.tStart = t  # local t and not account for scr refresh
            end_page_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(end_page_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'end_page_key.started')
            # update status
            end_page_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(end_page_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(end_page_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if end_page_key.status == STARTED and not waitOnFlip:
            theseKeys = end_page_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _end_page_key_allKeys.extend(theseKeys)
            if len(_end_page_key_allKeys):
                end_page_key.keys = _end_page_key_allKeys[-1].name  # just the last key pressed
                end_page_key.rt = _end_page_key_allKeys[-1].rt
                end_page_key.duration = _end_page_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in end_pageComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "end_page" ---
    for thisComponent in end_pageComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('end_page.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "end_page" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsWideText(filename + '.csv', delim='auto')
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # mark experiment handler as finished
    thisExp.status = FINISHED
    # shut down eyetracker, if there is one
    if deviceManager.getDevice('eyetracker') is not None:
        deviceManager.removeDevice('eyetracker')
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    # shut down eyetracker, if there is one
    if deviceManager.getDevice('eyetracker') is not None:
        deviceManager.removeDevice('eyetracker')
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
