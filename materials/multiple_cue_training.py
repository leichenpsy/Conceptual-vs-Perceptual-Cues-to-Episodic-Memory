#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2024.1.4),
    on July 24, 2024, at 11:03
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
psychopyVersion = '2024.1.4'
expName = 'multiple_cue_training'  # from the Builder filename that created this script
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
    'group': '',
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'psychopyVersion|hid': psychopyVersion,
}


# group refers to the order
# group1: single, multi-percept, multi-concept, single
# group2: single, multi-concept, multi-percept, single
# group3: multi-percept, single, single, multi-concept
# group4: multi-concept, single, single, multi-percept

df = pd.read_excel('multiple_cues.xlsx')
landscape_base_names = ['canyon', 'cliff', 'dune', 'glacier', 'island', 'meadow', 'pond', 'rainforest', 'sea', 'snowpeak', 'valley', 'waterfall']
df['landscape'] = None
target_categories = list(df['target_category'].unique())
shuffle(target_categories)
# Keep track of the current index in the target categories list
current_index = 0

for base_name in landscape_base_names:
    selected_indices = randchoice(range(1, 13), size=6, replace=False)
    selected_landscapes = [f'{base_name}{i}' for i in selected_indices]
    
    # Shuffle the selected landscapes
    shuffle(selected_landscapes)
    for landscape in selected_landscapes:
        category = target_categories[current_index % len(target_categories)]
        # Get the indices of rows for the current target category that have not been assigned a landscape yet
        category_indices = df[(df['target_category'] == category) & (df['landscape'].isna())].index.tolist()
        if category_indices:
            # Randomly select one of these indices and assign the landscape name
            selected_index = randchoice(category_indices)
            df.at[selected_index, 'landscape'] = landscape
        # Move to the next category
        current_index += 1

# Split the DataFrame into smaller DataFrames based on set_number
dfs_by_set = {set_number: df[df['set_number'] == set_number] for set_number in df['set_number'].unique()}

# Convert each smaller DataFrame to a list of dictionaries
list_of_dicts_by_set = [df_set.to_dict(orient='records') for df_set in dfs_by_set.values()]

# Combine all lists of dictionaries into a single list
combined_list_of_dicts = list_of_dicts_by_set

shuffle(combined_list_of_dicts)


learning1_list = combined_list_of_dicts[0] + combined_list_of_dicts[1]
learning2_list = combined_list_of_dicts[2] + combined_list_of_dicts[3]
learning3_list = learning1_list
learning4_list = learning2_list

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
_winSize = [2048, 1152]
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
        originPath='C:\\Users\\leich\\OneDrive - The Chinese University of Hong Kong\\materials\\multiple_cue_training.py',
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
            winType='pyglet', allowStencil=True,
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
        # initialise welcom_key
        welcome_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='welcome_key',
        )
    if deviceManager.getDevice('example_key') is None:
        # initialise example_key
        example_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='example_key',
        )
    if deviceManager.getDevice('review_example_start_key') is None:
        # initialise revewi_example_start_key
        review_example_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review_example_start_key',
        )
    if deviceManager.getDevice('prepare_formal_key') is None:
        # initialise prepare_formal_key
        prepare_formal_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='prepare_formal_key',
        )
    if deviceManager.getDevice('review1_start_key1') is None:
        # initialise review1_start1_key1
        review1_start_key1 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review1_start_key1',
        )
    if deviceManager.getDevice('review1_start_key2') is None:
        # initialise review1_start_key2
        review1_start_key2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review1_start_key2',
        )
    if deviceManager.getDevice('learning2_start_key') is None:
        # initialise learning2_start_key
        learning2_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='learning2_start_key',
        )
    if deviceManager.getDevice('review2_start_key1') is None:
        # initialise review2_start_key1
        review2_start_key1 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review2_start_key1',
        )
    if deviceManager.getDevice('review2_start_key2') is None:
        # initialise review2_start_key2
        review2_start_key2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review2_start_key2',
        )
    if deviceManager.getDevice('learning3_start_key') is None:
        # initialise learning3_start_key
        learning3_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='learning3_start_key',
        )
    if deviceManager.getDevice('review3_start_key1') is None:
        # initialise review3_start_key1
        review3_start_key1 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review3_start_key1',
        )
    if deviceManager.getDevice('review3_start_key2') is None:
        # initialise review3_start_key2
        review3_start_key2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review3_start_key2',
        )
    if deviceManager.getDevice('learning4_start_key') is None:
        # initialise learning4_start_key
        learning4_start_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='learning4_start_key',
        )
    if deviceManager.getDevice('review4_start_key1') is None:
        # initialise review4_start_key1
        review4_start_key1 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review4_start_key1',
        )
    if deviceManager.getDevice('review4_start_key2') is None:
        # initialise review4_start_key2
        review4_start_key2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='review4_start_key2',
        )
    if deviceManager.getDevice('endpage_key') is None:
        # initialise endpage_key
        endpage_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='endpage_key',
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
    
    # --- Initialize components for Routine "Welcome" ---
    welcome_texts = visual.TextStim(win=win, name='welcom_texts',
        text="Welcome to the experiment.\n\nIn this experiment, you will go through multiple learning and reviewing sessions. In the learning sessions, in each trial you will see a scene picture and an object  (animate or inanimate) presented simultaneouly on the screen. \n The scene picture is on the top and the object picture is on the bottom. \nYou need to try your best to remember these pictures and their paring information, like which scene picture is presented together with which object picture. Each pair of pcitures will be presented for 4 seconds.\n\nIn the reviewing sessions, you will need to recall the name of the object that is paired with the presented scene picture. In some reviewing sessions, we will provide additional cues to help you recall. These cues might be the picture that looks very similar to what you need to recall, or the pictures of the objects that in daily life relates very closely to what you need to recall. \n The cue picture is on the right side. \nYou will have 4 seconds to vividly recall the target picture and then have 10 seconds to type in the name in English. The correct object picture will reappear on the screen for 2 seconds after you type in the name. \n\nPlease inform the experimenter if you need further explanation about the procedures.\nIf you have no questions, please press 'Space' to see a few examples. \n",
        font='Arial',
        pos=(0, 0), height=0.025, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    welcome_key = keyboard.Keyboard(deviceName='welcome_key')
    
    # --- Initialize components for Routine "prepare_examples" ---
    example_instruction = visual.TextStim(win=win, name='example_instruction',
        text="Please press 'Space' to start the learning session example",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    example_key = keyboard.Keyboard(deviceName='example_key')
    
    # --- Initialize components for Routine "learning_example" ---
    learning_example_fix = visual.TextStim(win=win, name='learning_example_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    example_scene = visual.ImageStim(
        win=win,
        name='example_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    example_object = visual.ImageStim(
        win=win,
        name='example_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, -0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    
    # --- Initialize components for Routine "review_example_start" ---
    review_example_instruct = visual.TextStim(win=win, name='review_example_instruct',
        text="Now we will have a example of the review trials.\nPlease press 'Space' to start",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review_example_start_key = keyboard.Keyboard(deviceName='review_example_start_key')
    
    # --- Initialize components for Routine "review_example" ---
    review_example_fix = visual.TextStim(win=win, name='review_example_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    example_scene_cue = visual.ImageStim(
        win=win,
        name='example_scene_cue', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(-0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    example_object_cue = visual.ImageStim(
        win=win,
        name='example_object_cue', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    cue_inst = visual.TextStim(win=win, name='cue_inst',
        text='',
        font='Arial',
        pos=(0.3, -0.1), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    cue_question = visual.TextStim(win=win, name='cue_question',
        text='Please try your best to recall the object paired with this scene as vividly as possible.',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    example_question = visual.TextStim(win=win, name='example_question',
        text='What is the the name of the object? Please type in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    example_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='example_response',
         depth=-6, autoLog=True,
    )
    example_feedback = visual.ImageStim(
        win=win,
        name='example_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-7.0)
    
    # --- Initialize components for Routine "prepare" ---
    prepare_formal_key = keyboard.Keyboard(deviceName='prepare_formal_key')
    prepare_text = visual.TextStim(win=win, name='prepare_text',
        text="Do you have any questions?\n\nIf no question, please press 'Space' to start the first learning session",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    
    # --- Initialize components for Routine "learning1" ---
    learning1_fix = visual.TextStim(win=win, name='learning1_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning1_scene = visual.ImageStim(
        win=win,
        name='learning1_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    learning1_object = visual.ImageStim(
        win=win,
        name='learning1_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, -0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    
    # --- Initialize components for Routine "learning1_interval" ---
    l1_interval = visual.TextStim(win=win, name='l1_interval',
        text=None,
        font='Open Sans',
        pos=(0, 0), height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "learning1_break" ---
    learning1_break_instruct = visual.TextStim(win=win, name='learning1_break_instruct',
        text='The first learning session ends. Please take a short 3-minute break. ',
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review1_start1" ---
    review1_instruct1 = visual.TextStim(win=win, name='review1_instruct1',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review1_start_key1 = keyboard.Keyboard(deviceName='review1_start_key1')
    
    # --- Initialize components for Routine "review1_single" ---
    review1_single_fix = visual.TextStim(win=win, name='review1_single_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review1_single_scene = visual.ImageStim(
        win=win,
        name='review1_single_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review1_single_question = visual.TextStim(win=win, name='review1_single_question',
        text='Please recall as vividly as possible what object is paired with this scene?',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    review1_single_type_ins = visual.TextStim(win=win, name='review1_single_type_ins',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review1_single_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review1_single_response',
         depth=-4, autoLog=True,
    )
    review1_single_feedback = visual.ImageStim(
        win=win,
        name='review1_single_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)
    
    # --- Initialize components for Routine "review1_single_interval" ---
    r1_single_interval = visual.TextStim(win=win, name='r1_single_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review1_start2" ---
    review1_instruct2 = visual.TextStim(win=win, name='review1_instruct2',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review1_start_key2 = keyboard.Keyboard(deviceName='review1_start_key2')
    
    # --- Initialize components for Routine "review1_multi" ---
    review1_multi_fix = visual.TextStim(win=win, name='review1_multi_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review1_multi_scene = visual.ImageStim(
        win=win,
        name='review1_multi_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(-0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review1_multi_cue = visual.ImageStim(
        win=win,
        name='review1_multi_cue', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    review1_multi_question = visual.TextStim(win=win, name='review1_multi_question',
        text='Please recall as vividly as possible what object is paired with this scene?',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review1_multi_cue_ins = visual.TextStim(win=win, name='review1_multi_cue_ins',
        text=None,
        font='Arial',
        pos=(0.3, -0.1), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    review1_multi_type_inst = visual.TextStim(win=win, name='review1_multi_type_inst',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    review1_multi_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review1_multi_response',
         depth=-6, autoLog=True,
    )
    review1_multi_feedback = visual.ImageStim(
        win=win,
        name='review1_multi_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-7.0)
    
    # --- Initialize components for Routine "review1_multi_interval" ---
    r1_multi_interval = visual.TextStim(win=win, name='r1_multi_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "learning2_start" ---
    learning2_start_instruct = visual.TextStim(win=win, name='learning2_start_instruct',
        text="Now we will have another learning session. \nPlease press 'Space' to start.",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning2_start_key = keyboard.Keyboard(deviceName='learning2_start_key')
    learning2_break = visual.TextStim(win=win, name='learning2_break',
        text="Now, let's take a 1-min break",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    # --- Initialize components for Routine "learning2" ---
    learning2_fix = visual.TextStim(win=win, name='learning2_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning2_scene = visual.ImageStim(
        win=win,
        name='learning2_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    learning2_object = visual.ImageStim(
        win=win,
        name='learning2_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, -0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    
    # --- Initialize components for Routine "learning2_interval" ---
    l2_interval = visual.TextStim(win=win, name='l2_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review2_start1" ---
    review2_start_instruct1 = visual.TextStim(win=win, name='review2_start_instruct1',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review2_start_key1 = keyboard.Keyboard(deviceName='review2_start_key1')
    
    # --- Initialize components for Routine "review2_multi" ---
    review2_multi_fix = visual.TextStim(win=win, name='review2_multi_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review2_multi_scene = visual.ImageStim(
        win=win,
        name='review2_multi_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(-0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review2_multi_cue = visual.ImageStim(
        win=win,
        name='review2_multi_cue', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    review2_multiple_question = visual.TextStim(win=win, name='review2_multiple_question',
        text='Please recall as vividly as possible what object is paired with this scene?',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review2_multi_cue_inst = visual.TextStim(win=win, name='review2_multi_cue_inst',
        text=None,
        font='Arial',
        pos=(0.3, -0.1), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    review2_multi_response_inst = visual.TextStim(win=win, name='review2_multi_response_inst',
        text='Please type the name of the object in the box.',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    review2_multi_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review2_multi_response',
         depth=-6, autoLog=True,
    )
    review2_multi_feedback = visual.ImageStim(
        win=win,
        name='review2_multi_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-7.0)
    
    # --- Initialize components for Routine "review2_multi_interval" ---
    r2_multi_interval = visual.TextStim(win=win, name='r2_multi_interval',
        text='',
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review2_start2" ---
    review2_start_instruct2 = visual.TextStim(win=win, name='review2_start_instruct2',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review2_start_key2 = keyboard.Keyboard(deviceName='review2_start_key2')
    
    # --- Initialize components for Routine "review2_single" ---
    review2_single_fix = visual.TextStim(win=win, name='review2_single_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review2_single_scene = visual.ImageStim(
        win=win,
        name='review2_single_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    text = visual.TextStim(win=win, name='text',
        text='Please recall as vividly as possible the object paired with this scene',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    review2_single_response_inst = visual.TextStim(win=win, name='review2_single_response_inst',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review2_single_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review2_single_response',
         depth=-4, autoLog=True,
    )
    review2_single_feedback = visual.ImageStim(
        win=win,
        name='review2_single_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)
    
    # --- Initialize components for Routine "review2_single_interval" ---
    r2_single_interval = visual.TextStim(win=win, name='r2_single_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "learning3_start" ---
    learning3_start_instruct = visual.TextStim(win=win, name='learning3_start_instruct',
        text="Then we will have another learning session.\nPlease press 'Space' to start",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning3_break = visual.TextStim(win=win, name='learning3_break',
        text="Now, let's take take a 3-min break",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    learning3_start_key = keyboard.Keyboard(deviceName='learning3_start_key')
    
    # --- Initialize components for Routine "learning3" ---
    learning3_fix = visual.TextStim(win=win, name='learning3_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning3_scene = visual.ImageStim(
        win=win,
        name='learning3_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    learning3_object = visual.ImageStim(
        win=win,
        name='learning3_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, -0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    
    # --- Initialize components for Routine "learning3_interval" ---
    l3_interval = visual.TextStim(win=win, name='l3_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review3_start1" ---
    review3_start_instruct1 = visual.TextStim(win=win, name='review3_start_instruct1',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review3_start_key1 = keyboard.Keyboard(deviceName='review3_start_key1')
    
    # --- Initialize components for Routine "review3_single" ---
    review3_single_fix = visual.TextStim(win=win, name='review3_single_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review3_single_scene = visual.ImageStim(
        win=win,
        name='review3_single_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review3_single_question = visual.TextStim(win=win, name='review3_single_question',
        text='Please recall as vividly as possible the object paired with this scene.',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    review3_single_response_inst = visual.TextStim(win=win, name='review3_single_response_inst',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review3_single_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review3_single_response',
         depth=-4, autoLog=True,
    )
    review3_single_feedback = visual.ImageStim(
        win=win,
        name='review3_single_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)
    
    # --- Initialize components for Routine "review3_single_interval" ---
    r3_single_interval = visual.TextStim(win=win, name='r3_single_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review3_start2" ---
    review3_start_instruct2 = visual.TextStim(win=win, name='review3_start_instruct2',
        text='',
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review3_start_key2 = keyboard.Keyboard(deviceName='review3_start_key2')
    
    # --- Initialize components for Routine "review3_multi" ---
    review3_multi_fix = visual.TextStim(win=win, name='review3_multi_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review3_multi_scene = visual.ImageStim(
        win=win,
        name='review3_multi_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(-0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review3_multi_cue = visual.ImageStim(
        win=win,
        name='review3_multi_cue', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    review3_multi_cue_instr = visual.TextStim(win=win, name='review3_multi_cue_instr',
        text=None,
        font='Arial',
        pos=(0.3, -0.1), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review3_multi_question = visual.TextStim(win=win, name='review3_multi_question',
        text='Please recall as vividly as possible the object paired with this scene',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    review3_multi_response_inst = visual.TextStim(win=win, name='review3_multi_response_inst',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    review3_multi_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review3_multi_response',
         depth=-6, autoLog=True,
    )
    review3_multi_feedback = visual.ImageStim(
        win=win,
        name='review3_multi_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-7.0)
    
    # --- Initialize components for Routine "review3_multi_interval" ---
    r3_multi_interval = visual.TextStim(win=win, name='r3_multi_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "learning4_start" ---
    learning4_break = visual.TextStim(win=win, name='learning4_break',
        text="Now let's take a 1-min break.",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning4_instruct = visual.TextStim(win=win, name='learning4_instruct',
        text="Here, we have another learning session.\nPlease press 'Space' to start.",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    learning4_start_key = keyboard.Keyboard(deviceName='learning4_start_key')
    
    # --- Initialize components for Routine "learning4" ---
    learning4_fix = visual.TextStim(win=win, name='learning4_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    learning4_scene = visual.ImageStim(
        win=win,
        name='learning4_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    learning4_object = visual.ImageStim(
        win=win,
        name='learning4_object', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, -0.25), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    
    # --- Initialize components for Routine "learning4_interval" ---
    l4_interval = visual.TextStim(win=win, name='l4_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review4_start1" ---
    review4_start_instruct1 = visual.TextStim(win=win, name='review4_start_instruct1',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review4_start_key1 = keyboard.Keyboard(deviceName='review4_start_key1')
    
    # --- Initialize components for Routine "review_4_multi" ---
    review4_multi_fix = visual.TextStim(win=win, name='review4_multi_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review4_multi_scene = visual.ImageStim(
        win=win,
        name='review4_multi_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(-0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review4_multi_cue = visual.ImageStim(
        win=win,
        name='review4_multi_cue', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0.3, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    review4_multi_cue_inst = visual.TextStim(win=win, name='review4_multi_cue_inst',
        text='',
        font='Arial',
        pos=(0.3, -0.1), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review4_multi_question = visual.TextStim(win=win, name='review4_multi_question',
        text='Please recall as vividly as possible the object paired with this scene',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    review4_multi_response_inst = visual.TextStim(win=win, name='review4_multi_response_inst',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    review4_multi_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review4_multi_response',
         depth=-6, autoLog=True,
    )
    review4_multi_feedback = visual.ImageStim(
        win=win,
        name='review4_multi_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-7.0)
    
    # --- Initialize components for Routine "review4_multi_interval" ---
    r4_multi_interval = visual.TextStim(win=win, name='r4_multi_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "review4_start2" ---
    review4_start_instruct2 = visual.TextStim(win=win, name='review2_start_instruct4',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review4_start_key2 = keyboard.Keyboard(deviceName='review4_start_key2')
    
    # --- Initialize components for Routine "review4_single" ---
    review4_single_fix = visual.TextStim(win=win, name='review4_single_fix',
        text='+',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    review4_single_scene = visual.ImageStim(
        win=win,
        name='review4_single_scene', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0.15), size=(0.4, 0.4),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    review4_single_question = visual.TextStim(win=win, name='review4_single_question',
        text='Please recall as vividly as possible the object paired with this scene',
        font='Arial',
        pos=(0, -0.2), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    review4_single_response_inst = visual.TextStim(win=win, name='review4_single_response_inst',
        text='Please type the name of the object in the box',
        font='Arial',
        pos=(0, 0.3), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    review4_single_response = visual.TextBox2(
         win, text=None, placeholder='', font='Arial',
         pos=(0, 0),     letterHeight=0.05,
         size=(0.5, 0.5), borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=False, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor='black',
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='review4_single_response',
         depth=-4, autoLog=True,
    )
    review4_single_feedback = visual.ImageStim(
        win=win,
        name='review4_single_feedback', 
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)
    
    # --- Initialize components for Routine "review4_single_interval" ---
    r4_single_interval = visual.TextStim(win=win, name='r4_single_interval',
        text=None,
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "end_page" ---
    end_instruct = visual.TextStim(win=win, name='end_instruct',
        text='Please inform the experimenter for further instructions.',
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    endpage_key = keyboard.Keyboard(deviceName='endpage_key')
    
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
    
    def update_textbox(textbox):
        keys = defaultKeyboard.getKeys()
        current_texts = textbox.getText()
        for key in keys:
            if key == 'backspace':
                current_texts = current_texts[:-1]
            elif key == 'space':
                current_texts += ' '
            else:
                current_texts += key.name
        return current_texts


    # --- Prepare to start Routine "Welcome" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('Welcome.started', globalClock.getTime(format='float'))
    welcome_key.keys = []
    welcome_key.rt = []
    _welcome_key_allKeys = []
    # keep track of which components have finished
    WelcomeComponents = [welcome_texts, welcome_key]
    for thisComponent in WelcomeComponents:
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
    
    # --- Run Routine "Welcome" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *welcom_texts* updates
        
        # if welcome_texts is starting this frame...
        if welcome_texts.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            welcome_texts.frameNStart = frameN  # exact frame index
            welcome_texts.tStart = t  # local t and not account for scr refresh
            welcome_texts.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(welcome_texts, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            # thisExp.timestampOnFlip(win, 'welcome_texts.started')
            # update status
            welcome_texts.status = STARTED
            welcome_texts.setAutoDraw(True)
        
        # if welcom_texts is active this frame...
        if welcome_texts.status == STARTED:
            # update params
            pass
        
        # *welcom_key* updates
        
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
        for thisComponent in WelcomeComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Welcome" ---
    for thisComponent in WelcomeComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('Welcome.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "Welcome" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    

    

    # prepare the information for examples_loop
    examples_dic = [
    {'example_scene_pic':'sky','example_object_pic':'mushroom','example_cue_pic':'umbrella','example_cue_inst_sentence':'looks similar','example_cue_font_color':'yellow'},
    {'example_scene_pic':'field','example_object_pic':'microphone','example_cue_pic':'speaker','example_cue_inst_sentence':'semantically related', 'example_cue_font_color':'blue'}
    ]
    
    
    # set up handler to look after randomisation of conditions etc

    examples_loop = data.TrialHandler(examples_dic, nReps=1.0, method='random', 
        extraInfo=expInfo, originPath=-1,
        seed=None, name='examples_loop')
    thisExp.addLoop(examples_loop)  # add the loop to the experiment
    thisExamples_loop = examples_loop.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisExamples_loop.rgb)
    if thisExamples_loop != None:
        for paramName in thisExamples_loop:
            globals()[paramName] = thisExamples_loop[paramName]
    
    for thisExamples_loop in examples_loop:
        currentLoop = examples_loop
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisExamples_loop.rgb)
        if thisExamples_loop != None:
            for paramName in thisExamples_loop:
                globals()[paramName] = thisExamples_loop[paramName]

            # --- Prepare to start Routine "prepare_examples" ---
        continueRoutine = True
        # update component parameters for each repeat
        example_key.keys = []
        example_key.rt = []
        _example_key_allKeys = []
        # keep track of which components have finished
        prepare_examplesComponents = [example_instruction, example_key]
        for thisComponent in prepare_examplesComponents:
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
        
        # --- Run Routine "prepare_examples" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *example_instruction* updates
            
            # if example_instruction is starting this frame...
            if example_instruction.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_instruction.frameNStart = frameN  # exact frame index
                example_instruction.tStart = t  # local t and not account for scr refresh
                example_instruction.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_instruction, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_instruction.started')
                # update status
                example_instruction.status = STARTED
                example_instruction.setAutoDraw(True)
            
            # if example_instruction is active this frame...
            if example_instruction.status == STARTED:
                # update params
                pass
            
            # *example_key* updates
            waitOnFlip = False
            
            # if example_key is starting this frame...
            if example_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_key.frameNStart = frameN  # exact frame index
                example_key.tStart = t  # local t and not account for scr refresh
                example_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_key.started')
                # update status
                example_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(example_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(example_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if example_key.status == STARTED and not waitOnFlip:
                theseKeys = example_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _example_key_allKeys.extend(theseKeys)
                if len(_example_key_allKeys):
                    example_key.keys = _example_key_allKeys[-1].name  # just the last key pressed
                    example_key.rt = _example_key_allKeys[-1].rt
                    example_key.duration = _example_key_allKeys[-1].duration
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
            for thisComponent in prepare_examplesComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "prepare_examples" ---
        for thisComponent in prepare_examplesComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # check responses
        # if example_key.keys in ['', [], None]:  # No response was made
        #     example_key.keys = None
        
        # if example_key.keys != None:  # we had a response
        #     thisExp.addData('example_key.rt', example_key.rt)
        #     thisExp.addData('example_key.duration', example_key.duration)
        thisExp.nextEntry()
        # the Routine "prepare_examples" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

    
        
        # --- Prepare to start Routine "learning_example" ---
        continueRoutine = True
        # update component parameters for each repeat
        # thisExp.addData('learning_example.started', globalClock.getTime(format='float'))
        example_scene.setImage('images/' + example_scene_pic + '1.jpg')
        example_object.setImage('images/' + example_object_pic + '1.jpg')
        # keep track of which components have finished
        learning_exampleComponents = [learning_example_fix, example_scene, example_object]
        for thisComponent in learning_exampleComponents:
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
        
        # --- Run Routine "learning_example" ---
        routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 4.5:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *learning_example_fix* updates
            
            # if learning_example_fix is starting this frame...
            if learning_example_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                learning_example_fix.frameNStart = frameN  # exact frame index
                learning_example_fix.tStart = t  # local t and not account for scr refresh
                learning_example_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning_example_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning_example_fix.started')
                # update status
                learning_example_fix.status = STARTED
                learning_example_fix.setAutoDraw(True)
            
            # if learning_example_fix is active this frame...
            if learning_example_fix.status == STARTED:
                # update params
                pass
            
            # if learning_example_fix is stopping this frame...
            if learning_example_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning_example_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    learning_example_fix.tStop = t  # not accounting for scr refresh
                    learning_example_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    learning_example_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning_example_fix.stopped')
                    # update status
                    learning_example_fix.status = FINISHED
                    learning_example_fix.setAutoDraw(False)
            
            # *example_scene* updates
            
            # if example_scene is starting this frame...
            if example_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                example_scene.frameNStart = frameN  # exact frame index
                example_scene.tStart = t  # local t and not account for scr refresh
                example_scene.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_scene, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_scene.started')
                # update status
                example_scene.status = STARTED
                example_scene.setAutoDraw(True)
            
            # if example_scene is active this frame...
            if example_scene.status == STARTED:
                # update params
                pass
            
            # if example_scene is stopping this frame...
            if example_scene.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_scene.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    example_scene.tStop = t  # not accounting for scr refresh
                    example_scene.tStopRefresh = tThisFlipGlobal  # on global time
                    example_scene.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_scene.stopped')
                    # update status
                    example_scene.status = FINISHED
                    example_scene.setAutoDraw(False)
            
            # *example_object* updates
            
            # if example_object is starting this frame...
            if example_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                example_object.frameNStart = frameN  # exact frame index
                example_object.tStart = t  # local t and not account for scr refresh
                example_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_object.started')
                # update status
                example_object.status = STARTED
                example_object.setAutoDraw(True)
            
            # if example_object is active this frame...
            if example_object.status == STARTED:
                # update params
                pass
            
            # if example_object is stopping this frame...
            if example_object.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_object.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    example_object.tStop = t  # not accounting for scr refresh
                    example_object.tStopRefresh = tThisFlipGlobal  # on global time
                    example_object.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_object.stopped')
                    # update status
                    example_object.status = FINISHED
                    example_object.setAutoDraw(False)
            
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
            for thisComponent in learning_exampleComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning_example" ---
        for thisComponent in learning_exampleComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # thisExp.addData('learning_example.stopped', globalClock.getTime(format='float'))
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if routineForceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-4.500000)
        
        # --- Prepare to start Routine "review_example_start" ---
        continueRoutine = True
        # update component parameters for each repeat
        # thisExp.addData('review_example_start.started', globalClock.getTime(format='float'))
        review_example_start_key.keys = []
        review_example_start_key.rt = []
        _review_example_start_key_allKeys = []
        # keep track of which components have finished
        review_example_startComponents = [review_example_instruct, review_example_start_key]
        for thisComponent in review_example_startComponents:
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
        
        # --- Run Routine "review_example_start" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review_example_instruct* updates
            
            # if review_example_instruct is starting this frame...
            if review_example_instruct.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review_example_instruct.frameNStart = frameN  # exact frame index
                review_example_instruct.tStart = t  # local t and not account for scr refresh
                review_example_instruct.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review_example_instruct, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review_example_instruct.started')
                # update status
                review_example_instruct.status = STARTED
                review_example_instruct.setAutoDraw(True)
            
            # if review_example_instruct is active this frame...
            if review_example_instruct.status == STARTED:
                # update params
                pass
            
            # *revewi_example_start_key* updates
            waitOnFlip = False
            
            # if review_example_start_key is starting this frame...
            if review_example_start_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review_example_start_key.frameNStart = frameN  # exact frame index
                review_example_start_key.tStart = t  # local t and not account for scr refresh
                review_example_start_key.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review_example_start_key, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review_example_start_key.started')
                # update status
                review_example_start_key.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review_example_start_key.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review_example_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review_example_start_key.status == STARTED and not waitOnFlip:
                theseKeys = review_example_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review_example_start_key_allKeys.extend(theseKeys)
                if len(_review_example_start_key_allKeys):
                    review_example_start_key.keys = _review_example_start_key_allKeys[-1].name  # just the last key pressed
                    review_example_start_key.rt = _review_example_start_key_allKeys[-1].rt
                    review_example_start_key.duration = _review_example_start_key_allKeys[-1].duration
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
            for thisComponent in review_example_startComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review_example_start" ---
        for thisComponent in review_example_startComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # thisExp.addData('review_example_start.stopped', globalClock.getTime(format='float'))
        # check responses
        if review_example_start_key.keys in ['', [], None]:  # No response was made
            review_example_start_key.keys = None
        examples_loop.addData('review_example_start_key.keys',review_example_start_key.keys)
        if review_example_start_key.keys != None:  # we had a response
            examples_loop.addData('review_example_start_key.rt', review_example_start_key.rt)
            examples_loop.addData('review_example_start_key.duration', review_example_start_key.duration)
        # the Routine "review_example_start" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "review_example" ---
        continueRoutine = True
        # update component parameters for each repeat
        # thisExp.addData('review_example.started', globalClock.getTime(format='float'))
        example_scene_cue.setImage('images/' + example_scene_pic + '1.jpg')
        example_object_cue.setImage('images/' + example_cue_pic + '1.jpg')
        cue_inst.setText(example_cue_inst_sentence)
        cue_inst.setColor(example_cue_font_color,colorSpace = 'rgb')
        example_response.reset()
        example_feedback.setImage('images/' + example_object_pic + '1.jpg')
        # keep track of which components have finished
        review_exampleComponents = [review_example_fix, example_scene_cue, example_object_cue, cue_inst, cue_question, example_question, example_response, example_feedback]
        for thisComponent in review_exampleComponents:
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
        
        # --- Run Routine "review_example" ---
        routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 16.5:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review_example_fix* updates
            
            # if review_example_fix is starting this frame...
            if review_example_fix.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
                # keep track of start time/frame for later
                review_example_fix.frameNStart = frameN  # exact frame index
                review_example_fix.tStart = t  # local t and not account for scr refresh
                review_example_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review_example_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review_example_fix.started')
                # update status
                review_example_fix.status = STARTED
                review_example_fix.setAutoDraw(True)
            
            # if review_example_fix is active this frame...
            if review_example_fix.status == STARTED:
                # update params
                pass
            
            # if review_example_fix is stopping this frame...
            if review_example_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > review_example_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    review_example_fix.tStop = t  # not accounting for scr refresh
                    review_example_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    review_example_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review_example_fix.stopped')
                    # update status
                    review_example_fix.status = FINISHED
                    review_example_fix.setAutoDraw(False)
            
            # *example_scene_cue* updates
            
            # if example_scene_cue is starting this frame...
            if example_scene_cue.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                example_scene_cue.frameNStart = frameN  # exact frame index
                example_scene_cue.tStart = t  # local t and not account for scr refresh
                example_scene_cue.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_scene_cue, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_scene_cue.started')
                # update status
                example_scene_cue.status = STARTED
                example_scene_cue.setAutoDraw(True)
            
            # if example_scene_cue is active this frame...
            if example_scene_cue.status == STARTED:
                # update params
                pass
            
            # if example_scene_cue is stopping this frame...
            if example_scene_cue.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_scene_cue.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    example_scene_cue.tStop = t  # not accounting for scr refresh
                    example_scene_cue.tStopRefresh = tThisFlipGlobal  # on global time
                    example_scene_cue.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_scene_cue.stopped')
                    # update status
                    example_scene_cue.status = FINISHED
                    example_scene_cue.setAutoDraw(False)
            
            # *example_object_cue* updates
            
            # if example_object_cue is starting this frame...
            if example_object_cue.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                example_object_cue.frameNStart = frameN  # exact frame index
                example_object_cue.tStart = t  # local t and not account for scr refresh
                example_object_cue.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_object_cue, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_object_cue.started')
                # update status
                example_object_cue.status = STARTED
                example_object_cue.setAutoDraw(True)
            
            # if example_object_cue is active this frame...
            if example_object_cue.status == STARTED:
                # update params
                pass
            
            # if example_object_cue is stopping this frame...
            if example_object_cue.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_object_cue.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    example_object_cue.tStop = t  # not accounting for scr refresh
                    example_object_cue.tStopRefresh = tThisFlipGlobal  # on global time
                    example_object_cue.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_object_cue.stopped')
                    # update status
                    example_object_cue.status = FINISHED
                    example_object_cue.setAutoDraw(False)
            
            # *cue_inst* updates
            
            # if cue_inst is starting this frame...
            if cue_inst.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                cue_inst.frameNStart = frameN  # exact frame index
                cue_inst.tStart = t  # local t and not account for scr refresh
                cue_inst.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(cue_inst, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'cue_inst.started')
                # update status
                cue_inst.status = STARTED
                cue_inst.setAutoDraw(True)
            
            # if cue_inst is active this frame...
            if cue_inst.status == STARTED:
                # update params
                pass
            
            # if cue_inst is stopping this frame...
            if cue_inst.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > cue_inst.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    cue_inst.tStop = t  # not accounting for scr refresh
                    cue_inst.tStopRefresh = tThisFlipGlobal  # on global time
                    cue_inst.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'cue_inst.stopped')
                    # update status
                    cue_inst.status = FINISHED
                    cue_inst.setAutoDraw(False)
            
            # *cue_question* updates
            
            # if cue_question is starting this frame...
            if cue_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                cue_question.frameNStart = frameN  # exact frame index
                cue_question.tStart = t  # local t and not account for scr refresh
                cue_question.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(cue_question, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'cue_question.started')
                # update status
                cue_question.status = STARTED
                cue_question.setAutoDraw(True)
            
            # if cue_question is active this frame...
            if cue_question.status == STARTED:
                # update params
                pass
            
            # if cue_question is stopping this frame...
            if cue_question.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > cue_question.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    cue_question.tStop = t  # not accounting for scr refresh
                    cue_question.tStopRefresh = tThisFlipGlobal  # on global time
                    cue_question.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'cue_question.stopped')
                    # update status
                    cue_question.status = FINISHED
                    cue_question.setAutoDraw(False)
            
            # *example_question* updates
            
            # if example_question is starting this frame...
            if example_question.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                # keep track of start time/frame for later
                example_question.frameNStart = frameN  # exact frame index
                example_question.tStart = t  # local t and not account for scr refresh
                example_question.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_question, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_question.started')
                # update status
                example_question.status = STARTED
                example_question.setAutoDraw(True)
            
            # if example_question is active this frame...
            if example_question.status == STARTED:
                # update params
                pass
            
            # if example_question is stopping this frame...
            if example_question.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_question.tStartRefresh + 10-frameTolerance:
                    # keep track of stop time/frame for later
                    example_question.tStop = t  # not accounting for scr refresh
                    example_question.tStopRefresh = tThisFlipGlobal  # on global time
                    example_question.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_question.stopped')
                    # update status
                    example_question.status = FINISHED
                    example_question.setAutoDraw(False)
            
            # *example_response* updates
            
            # if example_response is starting this frame...
            if example_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                # keep track of start time/frame for later
                example_response.frameNStart = frameN  # exact frame index
                example_response.tStart = t  # local t and not account for scr refresh
                example_response.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_response, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_response.started')
                # update status
                example_response.status = STARTED
                example_response.setAutoDraw(True)
            
            # if example_response is active this frame...
            if example_response.status == STARTED:
                # update params
                current_texts = update_textbox(example_response)
                example_response.text = current_texts
                # example_response.setText(current_texts)
           
            
            # if textbox is stopping this frame...
            if example_response.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_response.tStartRefresh + 10-frameTolerance:
                    # keep track of stop time/frame for later
                    example_response.tStop = t  # not accounting for scr refresh
                    example_response.tStopRefresh = tThisFlipGlobal  # on global time
                    example_response.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_response.stopped')
                    # update status
                    example_response.status = FINISHED
                    example_response.setAutoDraw(False)
            
            # *example_feedback* updates
            
            # if example_feedback is starting this frame...
            if example_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                # keep track of start time/frame for later
                example_feedback.frameNStart = frameN  # exact frame index
                example_feedback.tStart = t  # local t and not account for scr refresh
                example_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_feedback, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_feedback.started')
                # update status
                example_feedback.status = STARTED
                example_feedback.setAutoDraw(True)
            
            # if example_feedback is active this frame...
            if example_feedback.status == STARTED:
                # update params
                pass
            
            # if example_answer is stopping this frame...
            if example_feedback.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > example_feedback.tStartRefresh + 2-frameTolerance:
                    # keep track of stop time/frame for later
                    example_feedback.tStop = t  # not accounting for scr refresh
                    example_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                    example_feedback.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'example_feedback.stopped')
                    # update status
                    example_feedback.status = FINISHED
                    example_feedback.setAutoDraw(False)
            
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
            for thisComponent in review_exampleComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review_example" ---
        for thisComponent in review_exampleComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # thisExp.addData('review_example.stopped', globalClock.getTime(format='float'))
        examples_loop.addData('example_response.text',example_response.text)
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if routineForceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-16.500000)
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'examples_loop'
    
    
    # --- Prepare to start Routine "prepare" ---
    continueRoutine = True
    # update component parameters for each repeat
    # thisExp.addData('prepare.started', globalClock.getTime(format='float'))
    prepare_formal_key.keys = []
    prepare_formal_key.rt = []
    _prepare_formal_key_allKeys = []
    # keep track of which components have finished
    prepareComponents = [prepare_formal_key, prepare_text]
    for thisComponent in prepareComponents:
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
    
    # --- Run Routine "prepare" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *prepare_formal_key* updates
        waitOnFlip = False
        
        # if prepare_formal_key is starting this frame...
        if prepare_formal_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            prepare_formal_key.frameNStart = frameN  # exact frame index
            prepare_formal_key.tStart = t  # local t and not account for scr refresh
            prepare_formal_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(prepare_formal_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'prepare_formal_key.started')
            # update status
            prepare_formal_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(prepare_formal_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(prepare_formal_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if prepare_formal_key.status == STARTED and not waitOnFlip:
            theseKeys = prepare_formal_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _prepare_formal_key_allKeys.extend(theseKeys)
            if len(_prepare_formal_key_allKeys):
                prepare_formal_key.keys = _prepare_formal_key_allKeys[-1].name  # just the last key pressed
                prepare_formal_key.rt = _prepare_formal_key_allKeys[-1].rt
                prepare_formal_key.duration = _prepare_formal_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # *prepare_text* updates
        
        # if prepare_text is starting this frame...
        if prepare_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            prepare_text.frameNStart = frameN  # exact frame index
            prepare_text.tStart = t  # local t and not account for scr refresh
            prepare_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(prepare_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'prepare_text.started')
            # update status
            prepare_text.status = STARTED
            prepare_text.setAutoDraw(True)
        
        # if prepare_text is active this frame...
        if prepare_text.status == STARTED:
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
        for thisComponent in prepareComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "prepare" ---
    for thisComponent in prepareComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # thisExp.addData('prepare.stopped', globalClock.getTime(format='float'))
    # check responses
    # if prepare_formal_key.keys in ['', [], None]:  # No response was made
    #     prepare_formal_key.keys = None
    # thisExp.addData('prepare_formal_key.keys',prepare_formal_key.keys)
    # if prepare_formal_key.keys != None:  # we had a response
    #     thisExp.addData('prepare_formal_key.rt', prepare_formal_key.rt)
    #     thisExp.addData('prepare_formal_key.duration', prepare_formal_key.duration)
    thisExp.nextEntry()
    # the Routine "prepare" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    shuffle(learning1_list)
    learning1 = learning1_list
    learning1_trials = data.TrialHandler(learning1, nReps=1.0, method='random',
        extraInfo=expInfo, originPath=-1,
        seed=None, name='learning1_trials')
    thisExp.addLoop(learning1_trials)  # add the loop to the experiment
    thisLearning1_trial = learning1_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisLearning1_trial.rgb)
    if thisLearning1_trial != None:
        for paramName in thisLearning1_trial:
            globals()[paramName] = thisLearning1_trial[paramName]
    
    for thisLearning1_trial in learning1_trials:
        currentLoop = learning1_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisLearning1_trial.rgb)
        if thisLearning1_trial != None:
            for paramName in thisLearning1_trial:
                globals()[paramName] = thisLearning1_trial[paramName]
        
        # --- Prepare to start Routine "learning1" ---
        continueRoutine = True
        # update component parameters for each repeat
        # thisExp.addData('learning1.started', globalClock.getTime(format='float'))
        learning1_scene.setImage('images/' + landscape + '.jpg')
        learning1_object.setImage('images/' + target + '1.jpg')
        # keep track of which components have finished
        learning1Components = [learning1_fix, learning1_scene, learning1_object]
        for thisComponent in learning1Components:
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
        
        # --- Run Routine "learning1" ---
        routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 4.5:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *learning1_fix* updates
            
            # if learning1_fix is starting this frame...
            if learning1_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                learning1_fix.frameNStart = frameN  # exact frame index
                learning1_fix.tStart = t  # local t and not account for scr refresh
                learning1_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning1_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning1_fix.started')
                # update status
                learning1_fix.status = STARTED
                learning1_fix.setAutoDraw(True)
            
            # if learning1_fix is active this frame...
            if learning1_fix.status == STARTED:
                # update params
                pass
            
            # if learning1_fix is stopping this frame...
            if learning1_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning1_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    learning1_fix.tStop = t  # not accounting for scr refresh
                    learning1_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    learning1_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning1_fix.stopped')
                    # update status
                    learning1_fix.status = FINISHED
                    learning1_fix.setAutoDraw(False)
            
            # *learning1_scene* updates
            
            # if learning1_scene is starting this frame...
            if learning1_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning1_scene.frameNStart = frameN  # exact frame index
                learning1_scene.tStart = t  # local t and not account for scr refresh
                learning1_scene.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning1_scene, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning1_scene.started')
                # update status
                learning1_scene.status = STARTED
                learning1_scene.setAutoDraw(True)
            
            # if learning1_scene is active this frame...
            if learning1_scene.status == STARTED:
                # update params
                pass
            
            # if learning1_scene is stopping this frame...
            if learning1_scene.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning1_scene.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning1_scene.tStop = t  # not accounting for scr refresh
                    learning1_scene.tStopRefresh = tThisFlipGlobal  # on global time
                    learning1_scene.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning1_scene.stopped')
                    # update status
                    learning1_scene.status = FINISHED
                    learning1_scene.setAutoDraw(False)
            
            # *learning1_object* updates
            
            # if learning1_object is starting this frame...
            if learning1_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning1_object.frameNStart = frameN  # exact frame index
                learning1_object.tStart = t  # local t and not account for scr refresh
                learning1_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning1_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning1_object.started')
                # update status
                learning1_object.status = STARTED
                learning1_object.setAutoDraw(True)
            
            # if learning1_object is active this frame...
            if learning1_object.status == STARTED:
                # update params
                pass
            
            # if learning1_object is stopping this frame...
            if learning1_object.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning1_object.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning1_object.tStop = t  # not accounting for scr refresh
                    learning1_object.tStopRefresh = tThisFlipGlobal  # on global time
                    learning1_object.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning1_object.stopped')
                    # update status
                    learning1_object.status = FINISHED
                    learning1_object.setAutoDraw(False)
            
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
            for thisComponent in learning1Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning1" ---
        for thisComponent in learning1Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # thisExp.addData('learning1.stopped', globalClock.getTime(format='float'))
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if routineForceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-4.500000)
        
        # --- Prepare to start Routine "learning1_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning1_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        learning1_intervalComponents = [l1_interval]
        for thisComponent in learning1_intervalComponents:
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
        
        # --- Run Routine "learning1_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *isi_rand1* updates
            
            # if isi_rand1 is starting this frame...
            if l1_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                l1_interval.frameNStart = frameN  # exact frame index
                l1_interval.tStart = t  # local t and not account for scr refresh
                l1_interval.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(l1_interval, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'l1_interval.started')
                # update status
                l1_interval.status = STARTED
                l1_interval.setAutoDraw(True)
            
            # if isi_rand1 is active this frame...
            if l1_interval.status == STARTED:
                # update params
                pass
            
            # if isi_rand1 is stopping this frame...
            if l1_interval.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > l1_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                    # keep track of stop time/frame for later
                    l1_interval.tStop = t  # not accounting for scr refresh
                    l1_interval.tStopRefresh = tThisFlipGlobal  # on global time
                    l1_interval.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'l1_interval.stopped')
                    # update status
                    l1_interval.status = FINISHED
                    l1_interval.setAutoDraw(False)
            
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
            for thisComponent in learning1_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning1_interval" ---
        for thisComponent in learning1_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning1_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "learning1_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'learning1_trials'
    
    
    # --- Prepare to start Routine "learning1_break" ---
    continueRoutine = False
    # update component parameters for each repeat
    thisExp.addData('learning1_break.started', globalClock.getTime(format='float'))
    # keep track of which components have finished
    learning1_breakComponents = [learning1_break_instruct]
    for thisComponent in learning1_breakComponents:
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
    
    # --- Run Routine "learning1_break" ---
    routineForceEnded = not continueRoutine
    while continueRoutine and routineTimer.getTime() < 60.0:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *learning1_break_instruct* updates
        
        # if learning1_break_instruct is starting this frame...
        if learning1_break_instruct.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            learning1_break_instruct.frameNStart = frameN  # exact frame index
            learning1_break_instruct.tStart = t  # local t and not account for scr refresh
            learning1_break_instruct.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning1_break_instruct, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning1_break_instruct.started')
            # update status
            learning1_break_instruct.status = STARTED
            learning1_break_instruct.setAutoDraw(True)
        
        # if learning1_break_instruct is active this frame...
        if learning1_break_instruct.status == STARTED:
            # update params
            pass
        
        # if learning1_break_instruct is stopping this frame...
        if learning1_break_instruct.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > learning1_break_instruct.tStartRefresh + 60-frameTolerance:
                # keep track of stop time/frame for later
                learning1_break_instruct.tStop = t  # not accounting for scr refresh
                learning1_break_instruct.tStopRefresh = tThisFlipGlobal  # on global time
                learning1_break_instruct.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning1_break_instruct.stopped')
                # update status
                learning1_break_instruct.status = FINISHED
                learning1_break_instruct.setAutoDraw(False)
        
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
        for thisComponent in learning1_breakComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "learning1_break" ---
    for thisComponent in learning1_breakComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('learning1_break.stopped', globalClock.getTime(format='float'))
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if routineForceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime()
    thisExp.nextEntry()
    

    def runReview1_start1(instruct_texts, instruct_text_color):
    # --- Prepare to start Routine "review1_start1" ---
        continueRoutine = True
        

        # update component parameters for each repeat
        thisExp.addData('review1_start1.started', globalClock.getTime(format='float'))
        review1_start_key1.keys = []
        review1_start_key1.rt = []
        _review1_start_key1_allKeys = []
        review1_instruct1.setText(instruct_texts)
        review1_instruct1.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review1_start1Components = [review1_instruct1, review1_start_key1]
        for thisComponent in review1_start1Components:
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
        
        # --- Run Routine "review1_start1" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review1_instruct1* updates
            
            # if review1_instruct1 is starting this frame...
            if review1_instruct1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review1_instruct1.frameNStart = frameN  # exact frame index
                review1_instruct1.tStart = t  # local t and not account for scr refresh
                review1_instruct1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review1_instruct1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review1_instruct1.started')
                # update status
                review1_instruct1.status = STARTED
                review1_instruct1.setAutoDraw(True)
            
            # if review1_instruct1 is active this frame...
            if review1_instruct1.status == STARTED:
                # update params
                pass
            
            # *review1_start1_key1* updates
            waitOnFlip = False
            
            # if review1_start1_key1 is starting this frame...
            if review1_start_key1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review1_start_key1.frameNStart = frameN  # exact frame index
                review1_start_key1.tStart = t  # local t and not account for scr refresh
                review1_start_key1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review1_start_key1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review1_start_key1.started')
                # update status
                review1_start_key1.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review1_start_key1.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review1_start_key1.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review1_start_key1.status == STARTED and not waitOnFlip:
                theseKeys = review1_start_key1.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review1_start_key1_allKeys.extend(theseKeys)
                if len(_review1_start_key1_allKeys):
                    review1_start_key1.keys = _review1_start_key1_allKeys[-1].name  # just the last key pressed
                    review1_start_key1.rt = _review1_start_key1_allKeys[-1].rt
                    review1_start_key1.duration = _review1_start_key1_allKeys[-1].duration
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
            for thisComponent in review1_start1Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()


        # --- Ending Routine "review1_start1" ---
        for thisComponent in review1_start1Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review1_start1.stopped', globalClock.getTime(format='float'))
        # check responses
        if review1_start_key1.keys in ['', [], None]:  # No response was made
            review1_start_key1.keys = None
        thisExp.addData('review1_start_key1.keys',review1_start_key1.keys)
        if review1_start_key1.keys != None:  # we had a response
            thisExp.addData('review1_start_key1.rt', review1_start_key1.rt)
            thisExp.addData('review1_start_key1.duration', review1_start_key1.duration)
        thisExp.nextEntry()
        # the Routine "review1_start1" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    
    def runReview1_single(list):
        # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review1_single_trials = data.TrialHandler(list, nReps=1.0, method='random',
        extraInfo=expInfo, originPath=-1,
        seed=None, name='review1_single_trials')
        thisExp.addLoop(review1_single_trials)  # add the loop to the experiment
        thisReview1_single_trial = review1_single_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview1_single_trial.rgb)
        if thisReview1_single_trial != None:
            for paramName in thisReview1_single_trial:
                globals()[paramName] = thisReview1_single_trial[paramName]
        
        for thisReview1_single_trial in review1_single_trials:
            currentLoop = review1_single_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview1_single_trial.rgb)
            if thisReview1_single_trial != None:
                for paramName in thisReview1_single_trial:
                    globals()[paramName] = thisReview1_single_trial[paramName]
            
            # --- Prepare to start Routine "review1_single" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review1_single.started', globalClock.getTime(format='float'))
            review1_single_scene.setImage('images/' + landscape + '.jpg')
            review1_single_response.reset()
            review1_single_feedback.setImage('images/' + target + '1.jpg')
            # keep track of which components have finished
            review1_singleComponents = [review1_single_fix, review1_single_scene, review1_single_question, review1_single_type_ins, review1_single_response, review1_single_feedback]
            for thisComponent in review1_singleComponents:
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
            
            # --- Run Routine "review1_single" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review1_single_fix* updates
                
                # if review1_single_fix is starting this frame...
                if review1_single_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review1_single_fix.frameNStart = frameN  # exact frame index
                    review1_single_fix.tStart = t  # local t and not account for scr refresh
                    review1_single_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_single_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_single_fix.started')
                    # update status
                    review1_single_fix.status = STARTED
                    review1_single_fix.setAutoDraw(True)
                
                # if review1_single_fix is active this frame...
                if review1_single_fix.status == STARTED:
                    # update params
                    pass
                
                # if review1_single_fix is stopping this frame...
                if review1_single_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_single_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_single_fix.tStop = t  # not accounting for scr refresh
                        review1_single_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_single_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_single_fix.stopped')
                        # update status
                        review1_single_fix.status = FINISHED
                        review1_single_fix.setAutoDraw(False)
                
                # *review1_single_scene* updates
                
                # if review1_single_scene is starting this frame...
                if review1_single_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_single_scene.frameNStart = frameN  # exact frame index
                    review1_single_scene.tStart = t  # local t and not account for scr refresh
                    review1_single_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_single_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_single_scene.started')
                    # update status
                    review1_single_scene.status = STARTED
                    review1_single_scene.setAutoDraw(True)
                
                # if review1_single_scene is active this frame...
                if review1_single_scene.status == STARTED:
                    # update params
                    pass
                
                # if review1_single_scene is stopping this frame...
                if review1_single_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_single_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_single_scene.tStop = t  # not accounting for scr refresh
                        review1_single_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_single_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_single_scene.stopped')
                        # update status
                        review1_single_scene.status = FINISHED
                        review1_single_scene.setAutoDraw(False)
                
                # *review1_single_question* updates
                
                # if review1_single_question is starting this frame...
                if review1_single_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_single_question.frameNStart = frameN  # exact frame index
                    review1_single_question.tStart = t  # local t and not account for scr refresh
                    review1_single_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_single_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_single_question.started')
                    # update status
                    review1_single_question.status = STARTED
                    review1_single_question.setAutoDraw(True)
                
                # if review1_single_question is active this frame...
                if review1_single_question.status == STARTED:
                    # update params
                    pass
                
                # if review1_single_question is stopping this frame...
                if review1_single_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_single_question.tStartRefresh + 4 -frameTolerance:
                        # keep track of stop time/frame for later
                        review1_single_question.tStop = t  # not accounting for scr refresh
                        review1_single_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_single_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_single_question.stopped')
                        # update status
                        review1_single_question.status = FINISHED
                        review1_single_question.setAutoDraw(False)
                
                # *review1_single_type_ins* updates
                
                # if review1_single_type_ins is starting this frame...
                if review1_single_type_ins.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_single_type_ins.frameNStart = frameN  # exact frame index
                    review1_single_type_ins.tStart = t  # local t and not account for scr refresh
                    review1_single_type_ins.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_single_type_ins, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_single_type_ins.started')
                    # update status
                    review1_single_type_ins.status = STARTED
                    review1_single_type_ins.setAutoDraw(True)
                
                # if review1_single_type_ins is active this frame...
                if review1_single_type_ins.status == STARTED:
                    # update params
                    pass
                
                # if review1_single_type_ins is stopping this frame...
                if review1_single_type_ins.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_single_type_ins.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_single_type_ins.tStop = t  # not accounting for scr refresh
                        review1_single_type_ins.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_single_type_ins.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_single_type_ins.stopped')
                        # update status
                        review1_single_type_ins.status = FINISHED
                        review1_single_type_ins.setAutoDraw(False)
                
                # *review1_single_response* updates
                
                # if review1_single_response is starting this frame...
                if review1_single_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_single_response.frameNStart = frameN  # exact frame index
                    review1_single_response.tStart = t  # local t and not account for scr refresh
                    review1_single_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_single_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_single_response.started')
                    # update status
                    review1_single_response.status = STARTED
                    review1_single_response.setAutoDraw(True)
                
                # if review1_single_response is active this frame...
                if review1_single_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review1_single_response)
                    review1_single_response.text = current_texts
                    # review1_single_response.setText(current_texts)
                    
                
                # if review1_single_response is stopping this frame...
                if review1_single_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_single_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_single_response.tStop = t  # not accounting for scr refresh
                        review1_single_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_single_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_single_response.stopped')
                        # update status
                        review1_single_response.status = FINISHED
                        review1_single_response.setAutoDraw(False)
                
                # *review1_single_feedback* updates
                
                # if review1_single_feedback is starting this frame...
                if review1_single_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_single_feedback.frameNStart = frameN  # exact frame index
                    review1_single_feedback.tStart = t  # local t and not account for scr refresh
                    review1_single_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_single_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_single_feedback.started')
                    # update status
                    review1_single_feedback.status = STARTED
                    review1_single_feedback.setAutoDraw(True)
                
                # if review1_single_feedback is active this frame...
                if review1_single_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review1_single_feedback is stopping this frame...
                if review1_single_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_single_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_single_feedback.tStop = t  # not accounting for scr refresh
                        review1_single_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_single_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_single_feedback.stopped')
                        # update status
                        review1_single_feedback.status = FINISHED
                        review1_single_feedback.setAutoDraw(False)
                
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
                for thisComponent in review1_singleComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review1_single" ---
            for thisComponent in review1_singleComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review1_single.stopped', globalClock.getTime(format='float'))
            review1_single_trials.addData('review1_single_response.text',review1_single_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review1_single_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review1_single_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review1_single_intervalComponents = [r1_single_interval]
            for thisComponent in review1_single_intervalComponents:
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
            
            # --- Run Routine "review1_single_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r1_single_interval* updates
                
                # if r1_single_interval is starting this frame...
                if r1_single_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r1_single_interval.frameNStart = frameN  # exact frame index
                    r1_single_interval.tStart = t  # local t and not account for scr refresh
                    r1_single_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r1_single_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r1_single_interval.started')
                    # update status
                    r1_single_interval.status = STARTED
                    r1_single_interval.setAutoDraw(True)
                
                # if r1_single_interval is active this frame...
                if r1_single_interval.status == STARTED:
                    # update params
                    pass
                
                # if r1_single_interval is stopping this frame...
                if r1_single_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r1_single_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r1_single_interval.tStop = t  # not accounting for scr refresh
                        r1_single_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r1_single_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r1_single_interval.stopped')
                        # update status
                        r1_single_interval.status = FINISHED
                        r1_single_interval.setAutoDraw(False)
                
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
                for thisComponent in review1_single_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review1_single_interval" ---
            for thisComponent in review1_single_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review1_single_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review1_single_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review1_single_trials'


    def runReview1_multi(list,type):
            # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review1_multi_trials = data.TrialHandler(list, nReps=1.0, method='random',
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review1_multi_trials')
        
        thisExp.addLoop(review1_multi_trials)  # add the loop to the experiment
        thisReview1_multi_trial = review1_multi_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview1_multi_trial.rgb)
        if thisReview1_multi_trial != None:
            for paramName in thisReview1_multi_trial:
                globals()[paramName] = thisReview1_multi_trial[paramName]
        
        for thisReview1_multi_trial in review1_multi_trials:
            currentLoop = review1_multi_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview1_multi_trial.rgb)
            if thisReview1_multi_trial != None:
                for paramName in thisReview1_multi_trial:
                    globals()[paramName] = thisReview1_multi_trial[paramName]
            
            # --- Prepare to start Routine "review1_multi" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review1_multi.started', globalClock.getTime(format='float'))
            review1_multi_scene.setImage('images/' + landscape + '.jpg')
            if type == 'semantic':
                review1_multi_cue.setImage('images/' + semantic + '1.jpg')
                review1_multi_cue_ins.setText('semantically related')
                review1_multi_cue_ins.setColor('blue', colorSpace = 'rgb')
            if type == 'perceptual':
                review1_multi_cue.setImage('images/' + perceptual + '1.jpg')
                review1_multi_cue_ins.setText('looks similar')
                review1_multi_cue_ins.setColor('yellow', colorSpace = 'rgb')
            review1_multi_response.reset()
            review1_multi_feedback.setImage('images/' + target + '1.jpg')
            # keep track of which components have finished
            review1_multiComponents = [review1_multi_fix, review1_multi_scene, review1_multi_cue, review1_multi_question, review1_multi_cue_ins, review1_multi_type_inst, review1_multi_response, review1_multi_feedback]
            for thisComponent in review1_multiComponents:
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
            
            # --- Run Routine "review1_multi" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review1_multi_fix* updates
                
                # if review1_multi_fix is starting this frame...
                if review1_multi_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_fix.frameNStart = frameN  # exact frame index
                    review1_multi_fix.tStart = t  # local t and not account for scr refresh
                    review1_multi_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_fix.started')
                    # update status
                    review1_multi_fix.status = STARTED
                    review1_multi_fix.setAutoDraw(True)
                
                # if review1_multi_fix is active this frame...
                if review1_multi_fix.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_fix is stopping this frame...
                if review1_multi_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_fix.tStop = t  # not accounting for scr refresh
                        review1_multi_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_fix.stopped')
                        # update status
                        review1_multi_fix.status = FINISHED
                        review1_multi_fix.setAutoDraw(False)
                
                # *review1_multi_scene* updates
                
                # if review1_multi_scene is starting this frame...
                if review1_multi_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_scene.frameNStart = frameN  # exact frame index
                    review1_multi_scene.tStart = t  # local t and not account for scr refresh
                    review1_multi_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_scene.started')
                    # update status
                    review1_multi_scene.status = STARTED
                    review1_multi_scene.setAutoDraw(True)
                
                # if review1_multi_scene is active this frame...
                if review1_multi_scene.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_scene is stopping this frame...
                if review1_multi_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_scene.tStop = t  # not accounting for scr refresh
                        review1_multi_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_scene.stopped')
                        # update status
                        review1_multi_scene.status = FINISHED
                        review1_multi_scene.setAutoDraw(False)
                
                # *review1_multi_cue* updates
                
                # if review1_multi_cue is starting this frame...
                if review1_multi_cue.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_cue.frameNStart = frameN  # exact frame index
                    review1_multi_cue.tStart = t  # local t and not account for scr refresh
                    review1_multi_cue.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_cue, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_cue.started')
                    # update status
                    review1_multi_cue.status = STARTED
                    review1_multi_cue.setAutoDraw(True)
                
                # if review1_multi_cue is active this frame...
                if review1_multi_cue.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_cue is stopping this frame...
                if review1_multi_cue.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_cue.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_cue.tStop = t  # not accounting for scr refresh
                        review1_multi_cue.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_cue.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_cue.stopped')
                        # update status
                        review1_multi_cue.status = FINISHED
                        review1_multi_cue.setAutoDraw(False)
                
                # *review1_multi_question* updates
                
                # if review1_multi_question is starting this frame...
                if review1_multi_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_question.frameNStart = frameN  # exact frame index
                    review1_multi_question.tStart = t  # local t and not account for scr refresh
                    review1_multi_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_question.started')
                    # update status
                    review1_multi_question.status = STARTED
                    review1_multi_question.setAutoDraw(True)
                
                # if review1_multi_question is active this frame...
                if review1_multi_question.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_question is stopping this frame...
                if review1_multi_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_question.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_question.tStop = t  # not accounting for scr refresh
                        review1_multi_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_question.stopped')
                        # update status
                        review1_multi_question.status = FINISHED
                        review1_multi_question.setAutoDraw(False)
                
                # *review1_multi_cue_ins* updates
                
                # if review1_multi_cue_ins is starting this frame...
                if review1_multi_cue_ins.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_cue_ins.frameNStart = frameN  # exact frame index
                    review1_multi_cue_ins.tStart = t  # local t and not account for scr refresh
                    review1_multi_cue_ins.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_cue_ins, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_cue_ins.started')
                    # update status
                    review1_multi_cue_ins.status = STARTED
                    review1_multi_cue_ins.setAutoDraw(True)
                
                # if review1_multi_cue_ins is active this frame...
                if review1_multi_cue_ins.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_cue_ins is stopping this frame...
                if review1_multi_cue_ins.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_cue_ins.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_cue_ins.tStop = t  # not accounting for scr refresh
                        review1_multi_cue_ins.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_cue_ins.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_cue_ins.stopped')
                        # update status
                        review1_multi_cue_ins.status = FINISHED
                        review1_multi_cue_ins.setAutoDraw(False)
                
                # *review1_multi_type_inst* updates
                
                # if review1_multi_type_inst is starting this frame...
                if review1_multi_type_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_type_inst.frameNStart = frameN  # exact frame index
                    review1_multi_type_inst.tStart = t  # local t and not account for scr refresh
                    review1_multi_type_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_type_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_type_inst.started')
                    # update status
                    review1_multi_type_inst.status = STARTED
                    review1_multi_type_inst.setAutoDraw(True)
                
                # if review1_multi_type_inst is active this frame...
                if review1_multi_type_inst.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_type_inst is stopping this frame...
                if review1_multi_type_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_type_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_type_inst.tStop = t  # not accounting for scr refresh
                        review1_multi_type_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_type_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_type_inst.stopped')
                        # update status
                        review1_multi_type_inst.status = FINISHED
                        review1_multi_type_inst.setAutoDraw(False)
                
                # *review1_multi_response* updates
                
                # if review1_multi_response is starting this frame...
                if review1_multi_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_response.frameNStart = frameN  # exact frame index
                    review1_multi_response.tStart = t  # local t and not account for scr refresh
                    review1_multi_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_response.started')
                    # update status
                    review1_multi_response.status = STARTED
                    review1_multi_response.setAutoDraw(True)
                
                # if review1_multi_response is active this frame...
                if review1_multi_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review1_multi_response)
                    review1_multi_response.text = current_texts
                    # review1_multi_response.setText(current_texts)
                    
                
                # if review1_multi_response is stopping this frame...
                if review1_multi_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_response.tStop = t  # not accounting for scr refresh
                        review1_multi_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_response.stopped')
                        # update status
                        review1_multi_response.status = FINISHED
                        review1_multi_response.setAutoDraw(False)
                
                # *review1_multi_feedback* updates
                
                # if review1_multi_feedback is starting this frame...
                if review1_multi_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review1_multi_feedback.frameNStart = frameN  # exact frame index
                    review1_multi_feedback.tStart = t  # local t and not account for scr refresh
                    review1_multi_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review1_multi_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review1_multi_feedback.started')
                    # update status
                    review1_multi_feedback.status = STARTED
                    review1_multi_feedback.setAutoDraw(True)
                
                # if review1_multi_feedback is active this frame...
                if review1_multi_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review1_multi_feedback is stopping this frame...
                if review1_multi_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review1_multi_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review1_multi_feedback.tStop = t  # not accounting for scr refresh
                        review1_multi_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review1_multi_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review1_multi_feedback.stopped')
                        # update status
                        review1_multi_feedback.status = FINISHED
                        review1_multi_feedback.setAutoDraw(False)
                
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
                for thisComponent in review1_multiComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review1_multi" ---
            for thisComponent in review1_multiComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review1_multi.stopped', globalClock.getTime(format='float'))
            review1_multi_trials.addData('review1_multi_response.text',review1_multi_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review1_multi_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review1_multi_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review1_multi_intervalComponents = [r1_multi_interval]
            for thisComponent in review1_multi_intervalComponents:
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
            
            # --- Run Routine "review1_multi_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r1_multi_interval* updates
                
                # if r1_multi_interval is starting this frame...
                if r1_multi_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r1_multi_interval.frameNStart = frameN  # exact frame index
                    r1_multi_interval.tStart = t  # local t and not account for scr refresh
                    r1_multi_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r1_multi_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r1_multi_interval.started')
                    # update status
                    r1_multi_interval.status = STARTED
                    r1_multi_interval.setAutoDraw(True)
                
                # if r1_multi_interval is active this frame...
                if r1_multi_interval.status == STARTED:
                    # update params
                    pass
                
                # if r1_multi_interval is stopping this frame...
                if r1_multi_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r1_multi_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r1_multi_interval.tStop = t  # not accounting for scr refresh
                        r1_multi_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r1_multi_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r1_multi_interval.stopped')
                        # update status
                        r1_multi_interval.status = FINISHED
                        r1_multi_interval.setAutoDraw(False)
                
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
                for thisComponent in review1_multi_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review1_multi_interval" ---
            for thisComponent in review1_multi_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review1_multi_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review1_multi_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review1_multi_trials'

    def runReview1_start2(instruct_texts, instruct_text_color):
        # --- Prepare to start Routine "review1_start2" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review1_start2.started', globalClock.getTime(format='float'))
        review1_start_key2.keys = []
        review1_start_key2.rt = []
        _review1_start_key2_allKeys = []
        review1_instruct2.setText(instruct_texts)
        review1_instruct2.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review1_start2Components = [review1_instruct2, review1_start_key2]
        for thisComponent in review1_start2Components:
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
        
        # --- Run Routine "review1_start2" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review1_instruct2* updates
            
            # if review1_instruct2 is starting this frame...
            if review1_instruct2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review1_instruct2.frameNStart = frameN  # exact frame index
                review1_instruct2.tStart = t  # local t and not account for scr refresh
                review1_instruct2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review1_instruct2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review1_instruct2.started')
                # update status
                review1_instruct2.status = STARTED
                review1_instruct2.setAutoDraw(True)
            
            # if review1_instruct2 is active this frame...
            if review1_instruct2.status == STARTED:
                # update params
                pass
            
            # *review1_start_key2* updates
            waitOnFlip = False
            
            # if review1_start_key2 is starting this frame...
            if review1_start_key2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review1_start_key2.frameNStart = frameN  # exact frame index
                review1_start_key2.tStart = t  # local t and not account for scr refresh
                review1_start_key2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review1_start_key2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review1_start_key2.started')
                # update status
                review1_start_key2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review1_start_key2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review1_start_key2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review1_start_key2.status == STARTED and not waitOnFlip:
                theseKeys = review1_start_key2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review1_start_key2_allKeys.extend(theseKeys)
                if len(_review1_start_key2_allKeys):
                    review1_start_key2.keys = _review1_start_key2_allKeys[-1].name  # just the last key pressed
                    review1_start_key2.rt = _review1_start_key2_allKeys[-1].rt
                    review1_start_key2.duration = _review1_start_key2_allKeys[-1].duration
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
            for thisComponent in review1_start2Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review1_start2" ---
        for thisComponent in review1_start2Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review1_start2.stopped', globalClock.getTime(format='float'))
        # check responses
        if review1_start_key2.keys in ['', [], None]:  # No response was made
            review1_start_key2.keys = None
        thisExp.addData('review1_start_key2.keys',review1_start_key2.keys)
        if review1_start_key2.keys != None:  # we had a response
            thisExp.addData('review1_start_key2.rt', review1_start_key2.rt)
            thisExp.addData('review1_start_key2.duration', review1_start_key2.duration)
        thisExp.nextEntry()
        # the Routine "review1_start2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()


    review_instruct_sentences = ['In this review session, you will see the scene picture as the only cue. \nPlease try your best to recall as vividly as possible, the object picture that was paired with the scene in the previous learning session. And type the name of the paired object in the textbox for response. The object picture will appear on the screen after you type the name. \nPlease press Space to start.',
                                'In this review session, you will see two cues including the scene picture and cue object picture. The cue object is in daily life semantically related to the object that you need to recall. \nPlease try your best to recall as vividly as possible, the object picture that was paired with the scene in the previous learning session. And type the name of the paired object in the textbox for response. The object picture will appear on the screen after you type the name. \nPlease press Space to start.',
                                'In this review session, you will see two cues including the scene picture and cue object picture. The cue object looks similar to the object that you need to recall. \nPlease try your best to recall as vividly as possible, the object picture that was paired with the scene in the previous learning session. And type the name of the paired object in the textbox for response. The object picture will appear on the screen after you type the name. \nPlease press Space to start.']
    instruct_texts = review_instruct_sentences[0]
    instruct_text_color = 'white'

    if str(expInfo['group']) == '1':
        runReview1_start1(instruct_texts, instruct_text_color)
        runReview1_single(combined_list_of_dicts[0])
        runReview1_start2(review_instruct_sentences[2],'yellow')
        runReview1_multi(combined_list_of_dicts[1], 'perceptual')

    if str(expInfo['group']) == '2':
        runReview1_start1(instruct_texts, instruct_text_color)
        runReview1_single(combined_list_of_dicts[0])
        runReview1_start2(review_instruct_sentences[1],'blue')
        runReview1_multi(combined_list_of_dicts[1], 'semantic')

    if str(expInfo['group']) == '3':
        runReview1_start1(review_instruct_sentences[2],'yellow')
        runReview1_multi(combined_list_of_dicts[0], 'perceptual')
        runReview1_start2(instruct_texts, instruct_text_color)
        runReview1_single(combined_list_of_dicts[1])

    if str(expInfo['group']) == '4':
        runReview1_start1(review_instruct_sentences[1],'blue')
        runReview1_multi(combined_list_of_dicts[0], 'semantic')
        runReview1_start2(instruct_texts, instruct_text_color)
        runReview1_single(combined_list_of_dicts[1])

   
    
    # --- Prepare to start Routine "learning2_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('learning2_start.started', globalClock.getTime(format='float'))
    learning2_start_key.keys = []
    learning2_start_key.rt = []
    _learning2_start_key_allKeys = []
    # keep track of which components have finished
    learning2_startComponents = [learning2_start_instruct, learning2_break, learning2_start_key]
    for thisComponent in learning2_startComponents:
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
    
    # --- Run Routine "learning2_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *learning2_break* updates
        
        # if learning2_break is starting this frame...
        if learning2_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            learning2_break.frameNStart = frameN  # exact frame index
            learning2_break.tStart = t  # local t and not account for scr refresh
            learning2_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning2_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning2_break.started')
            # update status
            learning2_break.status = STARTED
            learning2_break.setAutoDraw(True)
        
        # if learning2_break is active this frame...
        if learning2_break.status == STARTED:
            # update params
            pass
        
        # if learning2_break is stopping this frame...
        if learning2_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > learning2_break.tStartRefresh + 60-frameTolerance:
                # keep track of stop time/frame for later
                learning2_break.tStop = t  # not accounting for scr refresh
                learning2_break.tStopRefresh = tThisFlipGlobal  # on global time
                learning2_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning2_break.stopped')
                # update status
                learning2_break.status = FINISHED
                learning2_break.setAutoDraw(False)
        # *learning2_start_instruct* updates
        
        # if learning2_start_instruct is starting this frame...
        if learning2_start_instruct.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            learning2_start_instruct.frameNStart = frameN  # exact frame index
            learning2_start_instruct.tStart = t  # local t and not account for scr refresh
            learning2_start_instruct.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning2_start_instruct, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning2_start_instruct.started')
            # update status
            learning2_start_instruct.status = STARTED
            learning2_start_instruct.setAutoDraw(True)
        
        # if learning2_start_instruct is active this frame...
        if learning2_start_instruct.status == STARTED:
            # update params
            pass
        
        # *learning2_start_key* updates
        waitOnFlip = False
        
        # if learning2_start_key is starting this frame...
        if learning2_start_key.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            learning2_start_key.frameNStart = frameN  # exact frame index
            learning2_start_key.tStart = t  # local t and not account for scr refresh
            learning2_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning2_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning2_start_key.started')
            # update status
            learning2_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(learning2_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(learning2_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if learning2_start_key.status == STARTED and not waitOnFlip:
            theseKeys = learning2_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _learning2_start_key_allKeys.extend(theseKeys)
            if len(_learning2_start_key_allKeys):
                learning2_start_key.keys = _learning2_start_key_allKeys[-1].name  # just the last key pressed
                learning2_start_key.rt = _learning2_start_key_allKeys[-1].rt
                learning2_start_key.duration = _learning2_start_key_allKeys[-1].duration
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
        for thisComponent in learning2_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "learning2_start" ---
    for thisComponent in learning2_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('learning2_start.stopped', globalClock.getTime(format='float'))
    # check responses
    if learning2_start_key.keys in ['', [], None]:  # No response was made
        learning2_start_key.keys = None
    thisExp.addData('learning2_start_key.keys',learning2_start_key.keys)
    if learning2_start_key.keys != None:  # we had a response
        thisExp.addData('learning2_start_key.rt', learning2_start_key.rt)
        thisExp.addData('learning2_start_key.duration', learning2_start_key.duration)
    thisExp.nextEntry()
    # the Routine "learning2_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    

    # set up handler to look after randomisation of conditions etc
    shuffle(learning2_list)
    learning2 = learning2_list
    learning2_trials = data.TrialHandler(learning2, nReps=1.0, method='random',
        extraInfo=expInfo, originPath=-1,
        seed=None, name='learning2_trials')
    thisExp.addLoop(learning2_trials)  # add the loop to the experiment
    thisLearning2_trial = learning2_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisLearning2_trial.rgb)
    if thisLearning2_trial != None:
        for paramName in thisLearning2_trial:
            globals()[paramName] = thisLearning2_trial[paramName]
    
    for thisLearning2_trial in learning2_trials:
        currentLoop = learning2_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisLearning2_trial.rgb)
        if thisLearning2_trial != None:
            for paramName in thisLearning2_trial:
                globals()[paramName] = thisLearning2_trial[paramName]
        
        # --- Prepare to start Routine "learning2" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning2.started', globalClock.getTime(format='float'))
        learning2_scene.setImage('images/' + landscape + '.jpg')
        learning2_object.setImage('images/' + target + '1.jpg')
        # keep track of which components have finished
        learning2Components = [learning2_fix, learning2_scene, learning2_object]
        for thisComponent in learning2Components:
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
        
        # --- Run Routine "learning2" ---
        routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 4.5:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *learning2_fix* updates
            
            # if learning2_fix is starting this frame...
            if learning2_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                learning2_fix.frameNStart = frameN  # exact frame index
                learning2_fix.tStart = t  # local t and not account for scr refresh
                learning2_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning2_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning2_fix.started')
                # update status
                learning2_fix.status = STARTED
                learning2_fix.setAutoDraw(True)
            
            # if learning2_fix is active this frame...
            if learning2_fix.status == STARTED:
                # update params
                pass
            
            # if learning2_fix is stopping this frame...
            if learning2_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning2_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    learning2_fix.tStop = t  # not accounting for scr refresh
                    learning2_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    learning2_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning2_fix.stopped')
                    # update status
                    learning2_fix.status = FINISHED
                    learning2_fix.setAutoDraw(False)
            
            # *learning2_scene* updates
            
            # if learning2_scene is starting this frame...
            if learning2_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning2_scene.frameNStart = frameN  # exact frame index
                learning2_scene.tStart = t  # local t and not account for scr refresh
                learning2_scene.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning2_scene, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning2_scene.started')
                # update status
                learning2_scene.status = STARTED
                learning2_scene.setAutoDraw(True)
            
            # if learning2_scene is active this frame...
            if learning2_scene.status == STARTED:
                # update params
                pass
            
            # if learning2_scene is stopping this frame...
            if learning2_scene.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning2_scene.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning2_scene.tStop = t  # not accounting for scr refresh
                    learning2_scene.tStopRefresh = tThisFlipGlobal  # on global time
                    learning2_scene.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning2_scene.stopped')
                    # update status
                    learning2_scene.status = FINISHED
                    learning2_scene.setAutoDraw(False)
            
            # *learning2_object* updates
            
            # if learning2_object is starting this frame...
            if learning2_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning2_object.frameNStart = frameN  # exact frame index
                learning2_object.tStart = t  # local t and not account for scr refresh
                learning2_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning2_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning2_object.started')
                # update status
                learning2_object.status = STARTED
                learning2_object.setAutoDraw(True)
            
            # if learning2_object is active this frame...
            if learning2_object.status == STARTED:
                # update params
                pass
            
            # if learning2_object is stopping this frame...
            if learning2_object.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning2_object.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning2_object.tStop = t  # not accounting for scr refresh
                    learning2_object.tStopRefresh = tThisFlipGlobal  # on global time
                    learning2_object.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning2_object.stopped')
                    # update status
                    learning2_object.status = FINISHED
                    learning2_object.setAutoDraw(False)
            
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
            for thisComponent in learning2Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning2" ---
        for thisComponent in learning2Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning2.stopped', globalClock.getTime(format='float'))
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if routineForceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-4.500000)
        
        # --- Prepare to start Routine "learning2_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning2_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        learning2_intervalComponents = [l2_interval]
        for thisComponent in learning2_intervalComponents:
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
        
        # --- Run Routine "learning2_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *l2_interval* updates
            
            # if l2_interval is starting this frame...
            if l2_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                l2_interval.frameNStart = frameN  # exact frame index
                l2_interval.tStart = t  # local t and not account for scr refresh
                l2_interval.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(l2_interval, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'l2_interval.started')
                # update status
                l2_interval.status = STARTED
                l2_interval.setAutoDraw(True)
            
            # if l2_interval is active this frame...
            if l2_interval.status == STARTED:
                # update params
                pass
            
            # if l2_interval is stopping this frame...
            if l2_interval.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > l2_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                    # keep track of stop time/frame for later
                    l2_interval.tStop = t  # not accounting for scr refresh
                    l2_interval.tStopRefresh = tThisFlipGlobal  # on global time
                    l2_interval.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'l2_interval.stopped')
                    # update status
                    l2_interval.status = FINISHED
                    l2_interval.setAutoDraw(False)
            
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
            for thisComponent in learning2_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning2_interval" ---
        for thisComponent in learning2_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning2_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "learning2_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'learning2_trials'

    def runReview2_start1(instruct_texts, instruct_text_color):    
    
    # --- Prepare to start Routine "review2_start1" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review2_start1.started', globalClock.getTime(format='float'))
        review2_start_key1.keys = []
        review2_start_key1.rt = []
        _review2_start_key1_allKeys = []
        review2_start_instruct1.setText(instruct_texts)
        review2_start_instruct1.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review2_start1Components = [review2_start_instruct1, review2_start_key1]
        for thisComponent in review2_start1Components:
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
        
        # --- Run Routine "review2_start1" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review2_start_instruct1* updates
            
            # if review2_start_instruct1 is starting this frame...
            if review2_start_instruct1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review2_start_instruct1.frameNStart = frameN  # exact frame index
                review2_start_instruct1.tStart = t  # local t and not account for scr refresh
                review2_start_instruct1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review2_start_instruct1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review2_start_instruct1.started')
                # update status
                review2_start_instruct1.status = STARTED
                review2_start_instruct1.setAutoDraw(True)
            
            # if review2_start_instruct1 is active this frame...
            if review2_start_instruct1.status == STARTED:
                # update params
                pass
            
            # *review2_start_key1* updates
            waitOnFlip = False
            
            # if review2_start_key1 is starting this frame...
            if review2_start_key1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review2_start_key1.frameNStart = frameN  # exact frame index
                review2_start_key1.tStart = t  # local t and not account for scr refresh
                review2_start_key1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review2_start_key1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review2_start_key1.started')
                # update status
                review2_start_key1.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review2_start_key1.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review2_start_key1.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review2_start_key1.status == STARTED and not waitOnFlip:
                theseKeys = review2_start_key1.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review2_start_key1_allKeys.extend(theseKeys)
                if len(_review2_start_key1_allKeys):
                    review2_start_key1.keys = _review2_start_key1_allKeys[-1].name  # just the last key pressed
                    review2_start_key1.rt = _review2_start_key1_allKeys[-1].rt
                    review2_start_key1.duration = _review2_start_key1_allKeys[-1].duration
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
            for thisComponent in review2_start1Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review2_start1" ---
        for thisComponent in review2_start1Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review2_start1.stopped', globalClock.getTime(format='float'))
        # check responses
        if review2_start_key1.keys in ['', [], None]:  # No response was made
            review2_start_key1.keys = None
        thisExp.addData('review2_start_key1.keys',review2_start_key1.keys)
        if review2_start_key1.keys != None:  # we had a response
            thisExp.addData('review2_start_key1.rt', review2_start_key1.rt)
            thisExp.addData('review2_start_key1.duration', review2_start_key1.duration)
        thisExp.nextEntry()
        # the Routine "review2_start1" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    
    def runReview2_multi(list,type):
    # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review2_multi_trials = data.TrialHandler(list, nReps=1.0, method='random',
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review2_multi_trials')
        thisExp.addLoop(review2_multi_trials)  # add the loop to the experiment
        thisReview2_multi_trial = review2_multi_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview2_multi_trial.rgb)
        if thisReview2_multi_trial != None:
            for paramName in thisReview2_multi_trial:
                globals()[paramName] = thisReview2_multi_trial[paramName]
        
        for thisReview2_multi_trial in review2_multi_trials:
            currentLoop = review2_multi_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
                
            # abbreviate parameter names if possible (e.g. rgb = thisReview2_multi_trial.rgb)
            if thisReview2_multi_trial != None:
                for paramName in thisReview2_multi_trial:
                    globals()[paramName] = thisReview2_multi_trial[paramName]
            
            # --- Prepare to start Routine "review2_multi" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review2_multi.started', globalClock.getTime(format='float'))
            review2_multi_scene.setImage('images/' + landscape + '.jpg')
            if type == 'semantic':
                review2_multi_cue.setImage('images/' + semantic + '1.jpg')
                review2_multi_cue_inst.setText('semantically related')
                review2_multi_cue_inst.setColor('blue', colorSpace = 'rgb')
            if type == 'perceptual':
                review2_multi_cue.setImage('images/' + perceptual + '1.jpg')
                review2_multi_cue_inst.setText('looks similar')
                review2_multi_cue_inst.setColor('yellow', colorSpace = 'rgb')     
            review2_multi_response.reset()
            review2_multi_feedback.setImage('images/' + target + '1.jpg')
            # keep track of which components have finished
            review2_multiComponents = [review2_multi_fix, review2_multi_scene, review2_multi_cue, review2_multiple_question, review2_multi_cue_inst, review2_multi_response_inst, review2_multi_response, review2_multi_feedback]
            for thisComponent in review2_multiComponents:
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
            
            # --- Run Routine "review2_multi" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review2_multi_fix* updates
                
                # if review2_multi_fix is starting this frame...
                if review2_multi_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_fix.frameNStart = frameN  # exact frame index
                    review2_multi_fix.tStart = t  # local t and not account for scr refresh
                    review2_multi_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_fix.started')
                    # update status
                    review2_multi_fix.status = STARTED
                    review2_multi_fix.setAutoDraw(True)
                
                # if review2_multi_fix is active this frame...
                if review2_multi_fix.status == STARTED:
                    # update params
                    pass
                
                # if review2_multi_fix is stopping this frame...
                if review2_multi_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_fix.tStop = t  # not accounting for scr refresh
                        review2_multi_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_fix.stopped')
                        # update status
                        review2_multi_fix.status = FINISHED
                        review2_multi_fix.setAutoDraw(False)
                
                # *review2_multi_scene* updates
                
                # if review2_multi_scene is starting this frame...
                if review2_multi_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_scene.frameNStart = frameN  # exact frame index
                    review2_multi_scene.tStart = t  # local t and not account for scr refresh
                    review2_multi_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_scene.started')
                    # update status
                    review2_multi_scene.status = STARTED
                    review2_multi_scene.setAutoDraw(True)
                
                # if review2_multi_scene is active this frame...
                if review2_multi_scene.status == STARTED:
                    # update params
                    pass
                
                # if review2_multi_scene is stopping this frame...
                if review2_multi_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_scene.tStop = t  # not accounting for scr refresh
                        review2_multi_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_scene.stopped')
                        # update status
                        review2_multi_scene.status = FINISHED
                        review2_multi_scene.setAutoDraw(False)
                
                # *review2_multi_cue* updates
                
                # if review2_multi_cue is starting this frame...
                if review2_multi_cue.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_cue.frameNStart = frameN  # exact frame index
                    review2_multi_cue.tStart = t  # local t and not account for scr refresh
                    review2_multi_cue.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_cue, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_cue.started')
                    # update status
                    review2_multi_cue.status = STARTED
                    review2_multi_cue.setAutoDraw(True)
                
                # if review2_multi_cue is active this frame...
                if review2_multi_cue.status == STARTED:
                    # update params
                    pass
                
                # if review2_multi_cue is stopping this frame...
                if review2_multi_cue.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_cue.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_cue.tStop = t  # not accounting for scr refresh
                        review2_multi_cue.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_cue.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_cue.stopped')
                        # update status
                        review2_multi_cue.status = FINISHED
                        review2_multi_cue.setAutoDraw(False)
                
                # *review2_multiple_question* updates
                
                # if review2_multiple_question is starting this frame...
                if review2_multiple_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multiple_question.frameNStart = frameN  # exact frame index
                    review2_multiple_question.tStart = t  # local t and not account for scr refresh
                    review2_multiple_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multiple_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multiple_question.started')
                    # update status
                    review2_multiple_question.status = STARTED
                    review2_multiple_question.setAutoDraw(True)
                
                # if review2_multiple_question is active this frame...
                if review2_multiple_question.status == STARTED:
                    # update params
                    pass
                
                # if review2_multiple_question is stopping this frame...
                if review2_multiple_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multiple_question.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multiple_question.tStop = t  # not accounting for scr refresh
                        review2_multiple_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multiple_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multiple_question.stopped')
                        # update status
                        review2_multiple_question.status = FINISHED
                        review2_multiple_question.setAutoDraw(False)
                
                # *review2_multi_cue_inst* updates
                
                # if review2_multi_cue_inst is starting this frame...
                if review2_multi_cue_inst.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_cue_inst.frameNStart = frameN  # exact frame index
                    review2_multi_cue_inst.tStart = t  # local t and not account for scr refresh
                    review2_multi_cue_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_cue_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_cue_inst.started')
                    # update status
                    review2_multi_cue_inst.status = STARTED
                    review2_multi_cue_inst.setAutoDraw(True)
                
                # if review2_multi_cue_inst is active this frame...
                if review2_multi_cue_inst.status == STARTED:
                    # update params
                    pass
                
                # if review2_multi_cue_inst is stopping this frame...
                if review2_multi_cue_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_cue_inst.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_cue_inst.tStop = t  # not accounting for scr refresh
                        review2_multi_cue_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_cue_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_cue_inst.stopped')
                        # update status
                        review2_multi_cue_inst.status = FINISHED
                        review2_multi_cue_inst.setAutoDraw(False)
                
                # *review2_multi_response_inst* updates
                
                # if review2_multi_response_inst is starting this frame...
                if review2_multi_response_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_response_inst.frameNStart = frameN  # exact frame index
                    review2_multi_response_inst.tStart = t  # local t and not account for scr refresh
                    review2_multi_response_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_response_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_response_inst.started')
                    # update status
                    review2_multi_response_inst.status = STARTED
                    review2_multi_response_inst.setAutoDraw(True)
                
                # if review2_multi_response_inst is active this frame...
                if review2_multi_response_inst.status == STARTED:
                    # update params
                    pass
                
                # if review2_multi_response_inst is stopping this frame...
                if review2_multi_response_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_response_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_response_inst.tStop = t  # not accounting for scr refresh
                        review2_multi_response_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_response_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_response_inst.stopped')
                        # update status
                        review2_multi_response_inst.status = FINISHED
                        review2_multi_response_inst.setAutoDraw(False)
                
                # *review2_multi_response* updates
                
                # if review2_multi_response is starting this frame...
                if review2_multi_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_response.frameNStart = frameN  # exact frame index
                    review2_multi_response.tStart = t  # local t and not account for scr refresh
                    review2_multi_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_response.started')
                    # update status
                    review2_multi_response.status = STARTED
                    review2_multi_response.setAutoDraw(True)
                
                # if review2_multi_response is active this frame...
                if review2_multi_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review2_multi_response)
                    review2_multi_response.text = current_texts
                    # review2_multi_response.setText(current_texts)
                    
                
                # if review2_multi_response is stopping this frame...
                if review2_multi_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_response.tStop = t  # not accounting for scr refresh
                        review2_multi_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_response.stopped')
                        # update status
                        review2_multi_response.status = FINISHED
                        review2_multi_response.setAutoDraw(False)
                
                # *review2_multi_feedback* updates
                
                # if review2_multi_feedback is starting this frame...
                if review2_multi_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_multi_feedback.frameNStart = frameN  # exact frame index
                    review2_multi_feedback.tStart = t  # local t and not account for scr refresh
                    review2_multi_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_multi_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_multi_feedback.started')
                    # update status
                    review2_multi_feedback.status = STARTED
                    review2_multi_feedback.setAutoDraw(True)
                
                # if review2_multi_feedback is active this frame...
                if review2_multi_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review2_multi_feedback is stopping this frame...
                if review2_multi_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_multi_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_multi_feedback.tStop = t  # not accounting for scr refresh
                        review2_multi_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_multi_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_multi_feedback.stopped')
                        # update status
                        review2_multi_feedback.status = FINISHED
                        review2_multi_feedback.setAutoDraw(False)
                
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
                for thisComponent in review2_multiComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review2_multi" ---
            for thisComponent in review2_multiComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review2_multi.stopped', globalClock.getTime(format='float'))
            review2_multi_trials.addData('review2_multi_response.text',review2_multi_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review2_multi_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review2_multi_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review2_multi_intervalComponents = [r2_multi_interval]
            for thisComponent in review2_multi_intervalComponents:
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
            
            # --- Run Routine "review2_multi_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r2_multi_interval* updates
                
                # if r2_multi_interval is starting this frame...
                if r2_multi_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r2_multi_interval.frameNStart = frameN  # exact frame index
                    r2_multi_interval.tStart = t  # local t and not account for scr refresh
                    r2_multi_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r2_multi_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r2_multi_interval.started')
                    # update status
                    r2_multi_interval.status = STARTED
                    r2_multi_interval.setAutoDraw(True)
                
                # if r2_multi_interval is active this frame...
                if r2_multi_interval.status == STARTED:
                    # update params
                    pass
                
                # if r2_multi_interval is stopping this frame...
                if r2_multi_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r2_multi_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r2_multi_interval.tStop = t  # not accounting for scr refresh
                        r2_multi_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r2_multi_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r2_multi_interval.stopped')
                        # update status
                        r2_multi_interval.status = FINISHED
                        r2_multi_interval.setAutoDraw(False)
                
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
                for thisComponent in review2_multi_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review2_multi_interval" ---
            for thisComponent in review2_multi_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review2_multi_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review2_multi_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review2_multi_trials'
    
    def runReview2_start2(instruct_texts, instruct_text_color):
        # --- Prepare to start Routine "review2_start2" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review2_start2.started', globalClock.getTime(format='float'))
        review2_start_key2.keys = []
        review2_start_key2.rt = []
        _review2_start_key2_allKeys = []
        review2_start_instruct2.setText(instruct_texts)
        review2_start_instruct2.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review2_start2Components = [review2_start_instruct2, review2_start_key2]
        for thisComponent in review2_start2Components:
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
        
        # --- Run Routine "review2_start2" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review2_start_instruct2* updates
            
            # if review2_start_instruct2 is starting this frame...
            if review2_start_instruct2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review2_start_instruct2.frameNStart = frameN  # exact frame index
                review2_start_instruct2.tStart = t  # local t and not account for scr refresh
                review2_start_instruct2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review2_start_instruct2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review2_start_instruct2.started')
                # update status
                review2_start_instruct2.status = STARTED
                review2_start_instruct2.setAutoDraw(True)
            
            # if review2_start_instruct2 is active this frame...
            if review2_start_instruct2.status == STARTED:
                # update params
                pass
            
            # *review2_start_key2* updates
            waitOnFlip = False
            
            # if review2_start_key2 is starting this frame...
            if review2_start_key2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review2_start_key2.frameNStart = frameN  # exact frame index
                review2_start_key2.tStart = t  # local t and not account for scr refresh
                review2_start_key2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review2_start_key2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review2_start_key2.started')
                # update status
                review2_start_key2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review2_start_key2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review2_start_key2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review2_start_key2.status == STARTED and not waitOnFlip:
                theseKeys = review2_start_key2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review2_start_key2_allKeys.extend(theseKeys)
                if len(_review2_start_key2_allKeys):
                    review2_start_key2.keys = _review2_start_key2_allKeys[-1].name  # just the last key pressed
                    review2_start_key2.rt = _review2_start_key2_allKeys[-1].rt
                    review2_start_key2.duration = _review2_start_key2_allKeys[-1].duration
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
            for thisComponent in review2_start2Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review2_start2" ---
        for thisComponent in review2_start2Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review2_start2.stopped', globalClock.getTime(format='float'))
        # check responses
        if review2_start_key2.keys in ['', [], None]:  # No response was made
            review2_start_key2.keys = None
        thisExp.addData('review2_start_key2.keys',review2_start_key2.keys)
        if review2_start_key2.keys != None:  # we had a response
            thisExp.addData('review2_start_key2.rt', review2_start_key2.rt)
            thisExp.addData('review2_start_key2.duration', review2_start_key2.duration)
        thisExp.nextEntry()
        # the Routine "review2_start2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    
    def runReview2_single(list):
        # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review2_single_trials = data.TrialHandler(list, nReps=1.0, method='random',
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review2_single_trials')
        thisExp.addLoop(review2_single_trials)  # add the loop to the experiment
        thisReview2_single_trial = review2_single_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview2_single_trial.rgb)
        if thisReview2_single_trial != None:
            for paramName in thisReview2_single_trial:
                globals()[paramName] = thisReview2_single_trial[paramName]
        
        for thisReview2_single_trial in review2_single_trials:
            currentLoop = review2_single_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview2_single_trial.rgb)
            if thisReview2_single_trial != None:
                for paramName in thisReview2_single_trial:
                    globals()[paramName] = thisReview2_single_trial[paramName]
            
            # --- Prepare to start Routine "review2_single" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review2_single.started', globalClock.getTime(format='float'))
            review2_single_scene.setImage('images/' + landscape + '.jpg')
            review2_single_response.reset()
            review2_single_feedback.setImage('images/' + target + '1.jpg')
            # keep track of which components have finished
            review2_singleComponents = [review2_single_fix, review2_single_scene, text, review2_single_response_inst, review2_single_response, review2_single_feedback]
            for thisComponent in review2_singleComponents:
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
            
            # --- Run Routine "review2_single" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review2_single_fix* updates
                
                # if review2_single_fix is starting this frame...
                if review2_single_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review2_single_fix.frameNStart = frameN  # exact frame index
                    review2_single_fix.tStart = t  # local t and not account for scr refresh
                    review2_single_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_single_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_single_fix.started')
                    # update status
                    review2_single_fix.status = STARTED
                    review2_single_fix.setAutoDraw(True)
                
                # if review2_single_fix is active this frame...
                if review2_single_fix.status == STARTED:
                    # update params
                    pass
                
                # if review2_single_fix is stopping this frame...
                if review2_single_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_single_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_single_fix.tStop = t  # not accounting for scr refresh
                        review2_single_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_single_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_single_fix.stopped')
                        # update status
                        review2_single_fix.status = FINISHED
                        review2_single_fix.setAutoDraw(False)
                
                # *review2_single_scene* updates
                
                # if review2_single_scene is starting this frame...
                if review2_single_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_single_scene.frameNStart = frameN  # exact frame index
                    review2_single_scene.tStart = t  # local t and not account for scr refresh
                    review2_single_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_single_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_single_scene.started')
                    # update status
                    review2_single_scene.status = STARTED
                    review2_single_scene.setAutoDraw(True)
                
                # if review2_single_scene is active this frame...
                if review2_single_scene.status == STARTED:
                    # update params
                    pass
                
                # if review2_single_scene is stopping this frame...
                if review2_single_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_single_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_single_scene.tStop = t  # not accounting for scr refresh
                        review2_single_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_single_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_single_scene.stopped')
                        # update status
                        review2_single_scene.status = FINISHED
                        review2_single_scene.setAutoDraw(False)
                
                # *text* updates
                
                # if text is starting this frame...
                if text.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    text.frameNStart = frameN  # exact frame index
                    text.tStart = t  # local t and not account for scr refresh
                    text.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(text, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text.started')
                    # update status
                    text.status = STARTED
                    text.setAutoDraw(True)
                
                # if text is active this frame...
                if text.status == STARTED:
                    # update params
                    pass
                
                # if text is stopping this frame...
                if text.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > text.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        text.tStop = t  # not accounting for scr refresh
                        text.tStopRefresh = tThisFlipGlobal  # on global time
                        text.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'text.stopped')
                        # update status
                        text.status = FINISHED
                        text.setAutoDraw(False)
                
                # *review2_single_response_inst* updates
                
                # if review2_single_response_inst is starting this frame...
                if review2_single_response_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_single_response_inst.frameNStart = frameN  # exact frame index
                    review2_single_response_inst.tStart = t  # local t and not account for scr refresh
                    review2_single_response_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_single_response_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_single_response_inst.started')
                    # update status
                    review2_single_response_inst.status = STARTED
                    review2_single_response_inst.setAutoDraw(True)
                
                # if review2_single_response_inst is active this frame...
                if review2_single_response_inst.status == STARTED:
                    # update params
                    pass
                
                # if review2_single_response_inst is stopping this frame...
                if review2_single_response_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_single_response_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_single_response_inst.tStop = t  # not accounting for scr refresh
                        review2_single_response_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_single_response_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_single_response_inst.stopped')
                        # update status
                        review2_single_response_inst.status = FINISHED
                        review2_single_response_inst.setAutoDraw(False)
                
                # *review2_single_response* updates
                
                # if review2_single_response is starting this frame...
                if review2_single_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_single_response.frameNStart = frameN  # exact frame index
                    review2_single_response.tStart = t  # local t and not account for scr refresh
                    review2_single_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_single_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_single_response.started')
                    # update status
                    review2_single_response.status = STARTED
                    review2_single_response.setAutoDraw(True)
                
                # if review2_single_response is active this frame...
                if review2_single_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review2_single_response)
                    review2_single_response.text = current_texts
                    # review2_single_response.setText(current_texts)
                    
                
                # if review2_single_response is stopping this frame...
                if review2_single_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_single_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_single_response.tStop = t  # not accounting for scr refresh
                        review2_single_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_single_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_single_response.stopped')
                        # update status
                        review2_single_response.status = FINISHED
                        review2_single_response.setAutoDraw(False)
                
                # *review2_single_feedback* updates
                
                # if review2_single_feedback is starting this frame...
                if review2_single_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review2_single_feedback.frameNStart = frameN  # exact frame index
                    review2_single_feedback.tStart = t  # local t and not account for scr refresh
                    review2_single_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review2_single_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review2_single_feedback.started')
                    # update status
                    review2_single_feedback.status = STARTED
                    review2_single_feedback.setAutoDraw(True)
                
                # if review2_single_feedback is active this frame...
                if review2_single_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review2_single_feedback is stopping this frame...
                if review2_single_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review2_single_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review2_single_feedback.tStop = t  # not accounting for scr refresh
                        review2_single_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review2_single_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review2_single_feedback.stopped')
                        # update status
                        review2_single_feedback.status = FINISHED
                        review2_single_feedback.setAutoDraw(False)
                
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
                for thisComponent in review2_singleComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review2_single" ---
            for thisComponent in review2_singleComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review2_single.stopped', globalClock.getTime(format='float'))
            review2_single_trials.addData('review2_single_response.text',review2_single_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review2_single_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review2_single_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review2_single_intervalComponents = [r2_single_interval]
            for thisComponent in review2_single_intervalComponents:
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
            
            # --- Run Routine "review2_single_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r2_single_interval* updates
                
                # if r2_single_interval is starting this frame...
                if r2_single_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r2_single_interval.frameNStart = frameN  # exact frame index
                    r2_single_interval.tStart = t  # local t and not account for scr refresh
                    r2_single_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r2_single_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r2_single_interval.started')
                    # update status
                    r2_single_interval.status = STARTED
                    r2_single_interval.setAutoDraw(True)
                
                # if r2_single_interval is active this frame...
                if r2_single_interval.status == STARTED:
                    # update params
                    pass
                
                # if r2_single_interval is stopping this frame...
                if r2_single_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r2_single_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r2_single_interval.tStop = t  # not accounting for scr refresh
                        r2_single_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r2_single_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r2_single_interval.stopped')
                        # update status
                        r2_single_interval.status = FINISHED
                        r2_single_interval.setAutoDraw(False)
                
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
                for thisComponent in review2_single_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review2_single_interval" ---
            for thisComponent in review2_single_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review2_single_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review2_single_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review2_single_trials'

    if str(expInfo['group']) == '1':
        runReview2_start1(review_instruct_sentences[1],'blue')
        runReview2_multi(combined_list_of_dicts[2], 'semantic')

        runReview2_start2(instruct_texts, instruct_text_color)
        runReview2_single(combined_list_of_dicts[3])
    

    if str(expInfo['group']) == '2':
        runReview2_start1(review_instruct_sentences[2],'yellow')
        runReview2_multi(combined_list_of_dicts[2], 'perceptual')

        runReview2_start2(instruct_texts, instruct_text_color)
        runReview2_single(combined_list_of_dicts[3])


    if str(expInfo['group']) == '3':
        runReview2_start1(instruct_texts, instruct_text_color)
        runReview2_single(combined_list_of_dicts[2])

        runReview2_start2(review_instruct_sentences[1],'blue')
        runReview2_multi(combined_list_of_dicts[3], 'semantic')

    if str(expInfo['group']) == '4':
        runReview2_start1(instruct_texts, instruct_text_color)
        runReview2_single(combined_list_of_dicts[2])

        runReview2_start2(review_instruct_sentences[2],'yellow')
        runReview2_multi(combined_list_of_dicts[3], 'perceptual')

    
    # --- Prepare to start Routine "learning3_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('learning3_start.started', globalClock.getTime(format='float'))
    learning3_start_key.keys = []
    learning3_start_key.rt = []
    _learning3_start_key_allKeys = []
    # keep track of which components have finished
    learning3_startComponents = [learning3_start_instruct, learning3_break, learning3_start_key]
    for thisComponent in learning3_startComponents:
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
    
    # --- Run Routine "learning3_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *learning3_start_instruct* updates
        
        # if learning3_start_instruct is starting this frame...
        if learning3_start_instruct.status == NOT_STARTED and tThisFlip >= 180-frameTolerance:
            # keep track of start time/frame for later
            learning3_start_instruct.frameNStart = frameN  # exact frame index
            learning3_start_instruct.tStart = t  # local t and not account for scr refresh
            learning3_start_instruct.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning3_start_instruct, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning3_start_instruct.started')
            # update status
            learning3_start_instruct.status = STARTED
            learning3_start_instruct.setAutoDraw(True)
        
        # if learning3_start_instruct is active this frame...
        if learning3_start_instruct.status == STARTED:
            # update params
            pass
        
        # *learning3_break* updates
        
        # if learning3_break is starting this frame...
        if learning3_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            learning3_break.frameNStart = frameN  # exact frame index
            learning3_break.tStart = t  # local t and not account for scr refresh
            learning3_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning3_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning3_break.started')
            # update status
            learning3_break.status = STARTED
            learning3_break.setAutoDraw(True)
        
        # if learning3_break is active this frame...
        if learning3_break.status == STARTED:
            # update params
            pass
        
        # if learning3_break is stopping this frame...
        if learning3_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > learning3_break.tStartRefresh + 180-frameTolerance:
                # keep track of stop time/frame for later
                learning3_break.tStop = t  # not accounting for scr refresh
                learning3_break.tStopRefresh = tThisFlipGlobal  # on global time
                learning3_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning3_break.stopped')
                # update status
                learning3_break.status = FINISHED
                learning3_break.setAutoDraw(False)
        
        # *learning3_start_key* updates
        waitOnFlip = False
        
        # if learning3_start_key is starting this frame...
        if learning3_start_key.status == NOT_STARTED and tThisFlip >= 180-frameTolerance:
            # keep track of start time/frame for later
            learning3_start_key.frameNStart = frameN  # exact frame index
            learning3_start_key.tStart = t  # local t and not account for scr refresh
            learning3_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning3_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning3_start_key.started')
            # update status
            learning3_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(learning3_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(learning3_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if learning3_start_key.status == STARTED and not waitOnFlip:
            theseKeys = learning3_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _learning3_start_key_allKeys.extend(theseKeys)
            if len(_learning3_start_key_allKeys):
                learning3_start_key.keys = _learning3_start_key_allKeys[-1].name  # just the last key pressed
                learning3_start_key.rt = _learning3_start_key_allKeys[-1].rt
                learning3_start_key.duration = _learning3_start_key_allKeys[-1].duration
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
        for thisComponent in learning3_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "learning3_start" ---
    for thisComponent in learning3_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('learning3_start.stopped', globalClock.getTime(format='float'))
    # check responses
    if learning3_start_key.keys in ['', [], None]:  # No response was made
        learning3_start_key.keys = None
    thisExp.addData('learning3_start_key.keys',learning3_start_key.keys)
    if learning3_start_key.keys != None:  # we had a response
        thisExp.addData('learning3_start_key.rt', learning3_start_key.rt)
        thisExp.addData('learning3_start_key.duration', learning3_start_key.duration)
    thisExp.nextEntry()
    # the Routine "learning3_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    shuffle(learning3_list)
    learning3 = learning3_list
    learning3_trials = data.TrialHandler(learning3, nReps=1.0, method='random',
        extraInfo=expInfo, originPath=-1,
        seed=None, name='learning3_trials')
    thisExp.addLoop(learning3_trials)  # add the loop to the experiment
    thisLearning3_trial = learning3_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisLearning3_trial.rgb)
    if thisLearning3_trial != None:
        for paramName in thisLearning3_trial:
            globals()[paramName] = thisLearning3_trial[paramName]
    
    for thisLearning3_trial in learning3_trials:
        currentLoop = learning3_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisLearning3_trial.rgb)
        if thisLearning3_trial != None:
            for paramName in thisLearning3_trial:
                globals()[paramName] = thisLearning3_trial[paramName]
        
        # --- Prepare to start Routine "learning3" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning3.started', globalClock.getTime(format='float'))
        learning3_scene.setImage('images/' + landscape + '.jpg')
        learning3_object.setImage('images/' + target + '1.jpg')
        # keep track of which components have finished
        learning3Components = [learning3_fix, learning3_scene, learning3_object]
        for thisComponent in learning3Components:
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
        
        # --- Run Routine "learning3" ---
        routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 4.5:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *learning3_fix* updates
            
            # if learning3_fix is starting this frame...
            if learning3_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                learning3_fix.frameNStart = frameN  # exact frame index
                learning3_fix.tStart = t  # local t and not account for scr refresh
                learning3_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning3_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning3_fix.started')
                # update status
                learning3_fix.status = STARTED
                learning3_fix.setAutoDraw(True)
            
            # if learning3_fix is active this frame...
            if learning3_fix.status == STARTED:
                # update params
                pass
            
            # if learning3_fix is stopping this frame...
            if learning3_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning3_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    learning3_fix.tStop = t  # not accounting for scr refresh
                    learning3_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    learning3_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning3_fix.stopped')
                    # update status
                    learning3_fix.status = FINISHED
                    learning3_fix.setAutoDraw(False)
            
            # *learning3_scene* updates
            
            # if learning3_scene is starting this frame...
            if learning3_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning3_scene.frameNStart = frameN  # exact frame index
                learning3_scene.tStart = t  # local t and not account for scr refresh
                learning3_scene.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning3_scene, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning3_scene.started')
                # update status
                learning3_scene.status = STARTED
                learning3_scene.setAutoDraw(True)
            
            # if learning3_scene is active this frame...
            if learning3_scene.status == STARTED:
                # update params
                pass
            
            # if learning3_scene is stopping this frame...
            if learning3_scene.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning3_scene.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning3_scene.tStop = t  # not accounting for scr refresh
                    learning3_scene.tStopRefresh = tThisFlipGlobal  # on global time
                    learning3_scene.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning3_scene.stopped')
                    # update status
                    learning3_scene.status = FINISHED
                    learning3_scene.setAutoDraw(False)
            
            # *learning3_object* updates
            
            # if learning3_object is starting this frame...
            if learning3_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning3_object.frameNStart = frameN  # exact frame index
                learning3_object.tStart = t  # local t and not account for scr refresh
                learning3_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning3_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning3_object.started')
                # update status
                learning3_object.status = STARTED
                learning3_object.setAutoDraw(True)
            
            # if learning3_object is active this frame...
            if learning3_object.status == STARTED:
                # update params
                pass
            
            # if learning3_object is stopping this frame...
            if learning3_object.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning3_object.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning3_object.tStop = t  # not accounting for scr refresh
                    learning3_object.tStopRefresh = tThisFlipGlobal  # on global time
                    learning3_object.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning3_object.stopped')
                    # update status
                    learning3_object.status = FINISHED
                    learning3_object.setAutoDraw(False)
            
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
            for thisComponent in learning3Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning3" ---
        for thisComponent in learning3Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning3.stopped', globalClock.getTime(format='float'))
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if routineForceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-4.500000)
        
        # --- Prepare to start Routine "learning3_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning3_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        learning3_intervalComponents = [l3_interval]
        for thisComponent in learning3_intervalComponents:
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
        
        # --- Run Routine "learning3_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *l3_interval* updates
            
            # if l3_interval is starting this frame...
            if l3_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                l3_interval.frameNStart = frameN  # exact frame index
                l3_interval.tStart = t  # local t and not account for scr refresh
                l3_interval.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(l3_interval, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'l3_interval.started')
                # update status
                l3_interval.status = STARTED
                l3_interval.setAutoDraw(True)
            
            # if l3_interval is active this frame...
            if l3_interval.status == STARTED:
                # update params
                pass
            
            # if l3_interval is stopping this frame...
            if l3_interval.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > l3_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                    # keep track of stop time/frame for later
                    l3_interval.tStop = t  # not accounting for scr refresh
                    l3_interval.tStopRefresh = tThisFlipGlobal  # on global time
                    l3_interval.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'l3_interval.stopped')
                    # update status
                    l3_interval.status = FINISHED
                    l3_interval.setAutoDraw(False)
            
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
            for thisComponent in learning3_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning3_interval" ---
        for thisComponent in learning3_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning3_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "learning3_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'learning3_trials'
    
    def runReview3_start1(instruct_texts, instruct_text_color):
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review3_start1.started', globalClock.getTime(format='float'))
        review3_start_key1.keys = []
        review3_start_key1.rt = []
        _review3_start_key1_allKeys = []
        review3_start_instruct1.setText(instruct_texts)
        review3_start_instruct1.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review3_start1Components = [review3_start_instruct1, review3_start_key1]
        for thisComponent in review3_start1Components:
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
        
        # --- Run Routine "review3_start1" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review3_start_instruct1* updates
            
            # if review3_start_instruct1 is starting this frame...
            if review3_start_instruct1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review3_start_instruct1.frameNStart = frameN  # exact frame index
                review3_start_instruct1.tStart = t  # local t and not account for scr refresh
                review3_start_instruct1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review3_start_instruct1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review3_start_instruct1.started')
                # update status
                review3_start_instruct1.status = STARTED
                review3_start_instruct1.setAutoDraw(True)
            
            # if review3_start_instruct1 is active this frame...
            if review3_start_instruct1.status == STARTED:
                # update params
                pass
            
            # *review3_start_key1* updates
            waitOnFlip = False
            
            # if review3_start_key1 is starting this frame...
            if review3_start_key1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review3_start_key1.frameNStart = frameN  # exact frame index
                review3_start_key1.tStart = t  # local t and not account for scr refresh
                review3_start_key1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review3_start_key1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review3_start_key1.started')
                # update status
                review3_start_key1.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review3_start_key1.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review3_start_key1.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review3_start_key1.status == STARTED and not waitOnFlip:
                theseKeys = review3_start_key1.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review3_start_key1_allKeys.extend(theseKeys)
                if len(_review3_start_key1_allKeys):
                    review3_start_key1.keys = _review3_start_key1_allKeys[-1].name  # just the last key pressed
                    review3_start_key1.rt = _review3_start_key1_allKeys[-1].rt
                    review3_start_key1.duration = _review3_start_key1_allKeys[-1].duration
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
            for thisComponent in review3_start1Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review3_start1" ---
        for thisComponent in review3_start1Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review3_start1.stopped', globalClock.getTime(format='float'))
        # check responses
        if review3_start_key1.keys in ['', [], None]:  # No response was made
            review3_start_key1.keys = None
        thisExp.addData('review3_start_key1.keys',review3_start_key1.keys)
        if review3_start_key1.keys != None:  # we had a response
            thisExp.addData('review3_start_key1.rt', review3_start_key1.rt)
            thisExp.addData('review3_start_key1.duration', review3_start_key1.duration)
        thisExp.nextEntry()
        # the Routine "review3_start1" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

    def runReview3_single(list):   
        # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review3_single_trials = data.TrialHandler(list, nReps=1.0, method='random',
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review3_single_trials')
        thisExp.addLoop(review3_single_trials)  # add the loop to the experiment
        thisReview3_single_trial = review3_single_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview3_single_trial.rgb)
        if thisReview3_single_trial != None:
            for paramName in thisReview3_single_trial:
                globals()[paramName] = thisReview3_single_trial[paramName]
        
        for thisReview3_single_trial in review3_single_trials:
            currentLoop = review3_single_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview3_single_trial.rgb)
            if thisReview3_single_trial != None:
                for paramName in thisReview3_single_trial:
                    globals()[paramName] = thisReview3_single_trial[paramName]
            
            # --- Prepare to start Routine "review3_single" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review3_single.started', globalClock.getTime(format='float'))
            review3_single_scene.setImage('images/' + landscape + '.jpg')
            review3_single_response.reset()
            review3_single_feedback.setImage('images/' + target + '1.jpg')
            # keep track of which components have finished
            review3_singleComponents = [review3_single_fix, review3_single_scene, review3_single_question, review3_single_response_inst, review3_single_response, review3_single_feedback]
            for thisComponent in review3_singleComponents:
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
            
            # --- Run Routine "review3_single" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review3_single_fix* updates
                
                # if review3_single_fix is starting this frame...
                if review3_single_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review3_single_fix.frameNStart = frameN  # exact frame index
                    review3_single_fix.tStart = t  # local t and not account for scr refresh
                    review3_single_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_single_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_single_fix.started')
                    # update status
                    review3_single_fix.status = STARTED
                    review3_single_fix.setAutoDraw(True)
                
                # if review3_single_fix is active this frame...
                if review3_single_fix.status == STARTED:
                    # update params
                    pass
                
                # if review3_single_fix is stopping this frame...
                if review3_single_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_single_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_single_fix.tStop = t  # not accounting for scr refresh
                        review3_single_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_single_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_single_fix.stopped')
                        # update status
                        review3_single_fix.status = FINISHED
                        review3_single_fix.setAutoDraw(False)
                
                # *review3_single_scene* updates
                
                # if review3_single_scene is starting this frame...
                if review3_single_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_single_scene.frameNStart = frameN  # exact frame index
                    review3_single_scene.tStart = t  # local t and not account for scr refresh
                    review3_single_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_single_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_single_scene.started')
                    # update status
                    review3_single_scene.status = STARTED
                    review3_single_scene.setAutoDraw(True)
                
                # if review3_single_scene is active this frame...
                if review3_single_scene.status == STARTED:
                    # update params
                    pass
                
                # if review3_single_scene is stopping this frame...
                if review3_single_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_single_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_single_scene.tStop = t  # not accounting for scr refresh
                        review3_single_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_single_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_single_scene.stopped')
                        # update status
                        review3_single_scene.status = FINISHED
                        review3_single_scene.setAutoDraw(False)
                
                # *review3_single_question* updates
                
                # if review3_single_question is starting this frame...
                if review3_single_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_single_question.frameNStart = frameN  # exact frame index
                    review3_single_question.tStart = t  # local t and not account for scr refresh
                    review3_single_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_single_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_single_question.started')
                    # update status
                    review3_single_question.status = STARTED
                    review3_single_question.setAutoDraw(True)
                
                # if review3_single_question is active this frame...
                if review3_single_question.status == STARTED:
                    # update params
                    pass
                
                # if review3_single_question is stopping this frame...
                if review3_single_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_single_question.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_single_question.tStop = t  # not accounting for scr refresh
                        review3_single_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_single_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_single_question.stopped')
                        # update status
                        review3_single_question.status = FINISHED
                        review3_single_question.setAutoDraw(False)
                
                # *review3_single_response_inst* updates
                
                # if review3_single_response_inst is starting this frame...
                if review3_single_response_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_single_response_inst.frameNStart = frameN  # exact frame index
                    review3_single_response_inst.tStart = t  # local t and not account for scr refresh
                    review3_single_response_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_single_response_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_single_response_inst.started')
                    # update status
                    review3_single_response_inst.status = STARTED
                    review3_single_response_inst.setAutoDraw(True)
                
                # if review3_single_response_inst is active this frame...
                if review3_single_response_inst.status == STARTED:
                    # update params
                    pass
                
                # if review3_single_response_inst is stopping this frame...
                if review3_single_response_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_single_response_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_single_response_inst.tStop = t  # not accounting for scr refresh
                        review3_single_response_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_single_response_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_single_response_inst.stopped')
                        # update status
                        review3_single_response_inst.status = FINISHED
                        review3_single_response_inst.setAutoDraw(False)
                
                # *review3_single_response* updates
                
                # if review3_single_response is starting this frame...
                if review3_single_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_single_response.frameNStart = frameN  # exact frame index
                    review3_single_response.tStart = t  # local t and not account for scr refresh
                    review3_single_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_single_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_single_response.started')
                    # update status
                    review3_single_response.status = STARTED
                    review3_single_response.setAutoDraw(True)
                
                # if review3_single_response is active this frame...
                if review3_single_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review3_single_response)
                    review3_single_response.text = current_texts
                    # review3_single_response.setText(current_texts)
                    
                
                # if review3_single_response is stopping this frame...
                if review3_single_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_single_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_single_response.tStop = t  # not accounting for scr refresh
                        review3_single_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_single_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_single_response.stopped')
                        # update status
                        review3_single_response.status = FINISHED
                        review3_single_response.setAutoDraw(False)
                
                # *review3_single_feedback* updates
                
                # if review3_single_feedback is starting this frame...
                if review3_single_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_single_feedback.frameNStart = frameN  # exact frame index
                    review3_single_feedback.tStart = t  # local t and not account for scr refresh
                    review3_single_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_single_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_single_feedback.started')
                    # update status
                    review3_single_feedback.status = STARTED
                    review3_single_feedback.setAutoDraw(True)
                
                # if review3_single_feedback is active this frame...
                if review3_single_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review3_single_feedback is stopping this frame...
                if review3_single_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_single_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_single_feedback.tStop = t  # not accounting for scr refresh
                        review3_single_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_single_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_single_feedback.stopped')
                        # update status
                        review3_single_feedback.status = FINISHED
                        review3_single_feedback.setAutoDraw(False)
                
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
                for thisComponent in review3_singleComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review3_single" ---
            for thisComponent in review3_singleComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review3_single.stopped', globalClock.getTime(format='float'))
            review3_single_trials.addData('review3_single_response.text',review3_single_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review3_single_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review3_single_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review3_single_intervalComponents = [r3_single_interval]
            for thisComponent in review3_single_intervalComponents:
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
            
            # --- Run Routine "review3_single_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r3_single_interval* updates
                
                # if r3_single_interval is starting this frame...
                if r3_single_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r3_single_interval.frameNStart = frameN  # exact frame index
                    r3_single_interval.tStart = t  # local t and not account for scr refresh
                    r3_single_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r3_single_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r3_single_interval.started')
                    # update status
                    r3_single_interval.status = STARTED
                    r3_single_interval.setAutoDraw(True)
                
                # if r3_single_interval is active this frame...
                if r3_single_interval.status == STARTED:
                    # update params
                    pass
                
                # if r3_single_interval is stopping this frame...
                if r3_single_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r3_single_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r3_single_interval.tStop = t  # not accounting for scr refresh
                        r3_single_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r3_single_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r3_single_interval.stopped')
                        # update status
                        r3_single_interval.status = FINISHED
                        r3_single_interval.setAutoDraw(False)
                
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
                for thisComponent in review3_single_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review3_single_interval" ---
            for thisComponent in review3_single_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review3_single_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review3_single_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review3_single_trials'
    
    def runReview3_start2(instruct_texts, instruct_text_color):
    
        # --- Prepare to start Routine "review3_start2" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review3_start2.started', globalClock.getTime(format='float'))
        review3_start_key2.keys = []
        review3_start_key2.rt = []
        _review3_start_key2_allKeys = []
        review3_start_instruct2.setText(instruct_texts)
        review3_start_instruct2.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review3_start2Components = [review3_start_instruct2, review3_start_key2]
        for thisComponent in review3_start2Components:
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
        
        # --- Run Routine "review3_start2" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review3_start_instruct2* updates
            
            # if review3_start_instruct2 is starting this frame...
            if review3_start_instruct2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review3_start_instruct2.frameNStart = frameN  # exact frame index
                review3_start_instruct2.tStart = t  # local t and not account for scr refresh
                review3_start_instruct2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review3_start_instruct2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review3_start_instruct2.started')
                # update status
                review3_start_instruct2.status = STARTED
                review3_start_instruct2.setAutoDraw(True)
            
            # if review3_start_instruct2 is active this frame...
            if review3_start_instruct2.status == STARTED:
                # update params
                pass
            
            # *review3_start_key2* updates
            waitOnFlip = False
            
            # if review3_start_key2 is starting this frame...
            if review3_start_key2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review3_start_key2.frameNStart = frameN  # exact frame index
                review3_start_key2.tStart = t  # local t and not account for scr refresh
                review3_start_key2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review3_start_key2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review3_start_key2.started')
                # update status
                review3_start_key2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review3_start_key2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review3_start_key2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review3_start_key2.status == STARTED and not waitOnFlip:
                theseKeys = review3_start_key2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review3_start_key2_allKeys.extend(theseKeys)
                if len(_review3_start_key2_allKeys):
                    review3_start_key2.keys = _review3_start_key2_allKeys[-1].name  # just the last key pressed
                    review3_start_key2.rt = _review3_start_key2_allKeys[-1].rt
                    review3_start_key2.duration = _review3_start_key2_allKeys[-1].duration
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
            for thisComponent in review3_start2Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review3_start2" ---
        for thisComponent in review3_start2Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review3_start2.stopped', globalClock.getTime(format='float'))
        # check responses
        if review3_start_key2.keys in ['', [], None]:  # No response was made
            review3_start_key2.keys = None
        thisExp.addData('review3_start_key2.keys',review3_start_key2.keys)
        if review3_start_key2.keys != None:  # we had a response
            thisExp.addData('review3_start_key2.rt', review3_start_key2.rt)
            thisExp.addData('review3_start_key2.duration', review3_start_key2.duration)
        thisExp.nextEntry()
        # the Routine "review3_start2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

    def runReview3_multi(list, type):      
        # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review3_multi_trials = data.TrialHandler(list, nReps=1.0, method='random', 
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review3_multi_trials')
        thisExp.addLoop(review3_multi_trials)  # add the loop to the experiment
        thisReview3_multi_trial = review3_multi_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview3_multi_trial.rgb)
        if thisReview3_multi_trial != None:
            for paramName in thisReview3_multi_trial:
                globals()[paramName] = thisReview3_multi_trial[paramName]
        
        for thisReview3_multi_trial in review3_multi_trials:
            currentLoop = review3_multi_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview3_multi_trial.rgb)
            if thisReview3_multi_trial != None:
                for paramName in thisReview3_multi_trial:
                    globals()[paramName] = thisReview3_multi_trial[paramName]
      
            # --- Prepare to start Routine "review3_multi" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review3_multi.started', globalClock.getTime(format='float'))
            review3_multi_scene.setImage('images/' + landscape + '.jpg')
            review3_multi_response.reset()
            review3_multi_feedback.setImage('images/' + target + '1.jpg')
            if type == 'semantic':
                    review3_multi_cue.setImage('images/' + semantic + '1.jpg')
                    review3_multi_cue_instr.setText('semantically related')
                    review3_multi_cue_instr.setColor('blue', colorSpace = 'rgb')
            if type == 'perceptual':
                    review3_multi_cue.setImage('images/' + perceptual + '1.jpg')
                    review3_multi_cue_instr.setText('looks similar')
                    review3_multi_cue_instr.setColor('yellow', colorSpace = 'rgb') 
            
            # keep track of which components have finished
            review3_multiComponents = [review3_multi_fix, review3_multi_scene, review3_multi_cue, review3_multi_cue_instr, review3_multi_question, review3_multi_response_inst, review3_multi_response, review3_multi_feedback]
            for thisComponent in review3_multiComponents:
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
        
            # --- Run Routine "review3_multi" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review3_multi_fix* updates
                
                # if review3_multi_fix is starting this frame...
                if review3_multi_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_fix.frameNStart = frameN  # exact frame index
                    review3_multi_fix.tStart = t  # local t and not account for scr refresh
                    review3_multi_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_fix.started')
                    # update status
                    review3_multi_fix.status = STARTED
                    review3_multi_fix.setAutoDraw(True)
                
                # if review3_multi_fix is active this frame...
                if review3_multi_fix.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_fix is stopping this frame...
                if review3_multi_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_fix.tStop = t  # not accounting for scr refresh
                        review3_multi_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_fix.stopped')
                        # update status
                        review3_multi_fix.status = FINISHED
                        review3_multi_fix.setAutoDraw(False)
                
                # *review3_multi_scene* updates
                
                # if review3_multi_scene is starting this frame...
                if review3_multi_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_scene.frameNStart = frameN  # exact frame index
                    review3_multi_scene.tStart = t  # local t and not account for scr refresh
                    review3_multi_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_scene.started')
                    # update status
                    review3_multi_scene.status = STARTED
                    review3_multi_scene.setAutoDraw(True)
                
                # if review3_multi_scene is active this frame...
                if review3_multi_scene.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_scene is stopping this frame...
                if review3_multi_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_scene.tStop = t  # not accounting for scr refresh
                        review3_multi_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_scene.stopped')
                        # update status
                        review3_multi_scene.status = FINISHED
                        review3_multi_scene.setAutoDraw(False)
                
                # *review3_multi_cue* updates
                
                # if review3_multi_cue is starting this frame...
                if review3_multi_cue.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_cue.frameNStart = frameN  # exact frame index
                    review3_multi_cue.tStart = t  # local t and not account for scr refresh
                    review3_multi_cue.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_cue, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_cue.started')
                    # update status
                    review3_multi_cue.status = STARTED
                    review3_multi_cue.setAutoDraw(True)
                
                # if review3_multi_cue is active this frame...
                if review3_multi_cue.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_cue is stopping this frame...
                if review3_multi_cue.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_cue.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_cue.tStop = t  # not accounting for scr refresh
                        review3_multi_cue.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_cue.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_cue.stopped')
                        # update status
                        review3_multi_cue.status = FINISHED
                        review3_multi_cue.setAutoDraw(False)
                
                # *review3_multi_cue_instr* updates
                
                # if review3_multi_cue_instr is starting this frame...
                if review3_multi_cue_instr.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_cue_instr.frameNStart = frameN  # exact frame index
                    review3_multi_cue_instr.tStart = t  # local t and not account for scr refresh
                    review3_multi_cue_instr.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_cue_instr, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_cue_instr.started')
                    # update status
                    review3_multi_cue_instr.status = STARTED
                    review3_multi_cue_instr.setAutoDraw(True)
                
                # if review3_multi_cue_instr is active this frame...
                if review3_multi_cue_instr.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_cue_instr is stopping this frame...
                if review3_multi_cue_instr.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_cue_instr.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_cue_instr.tStop = t  # not accounting for scr refresh
                        review3_multi_cue_instr.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_cue_instr.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_cue_instr.stopped')
                        # update status
                        review3_multi_cue_instr.status = FINISHED
                        review3_multi_cue_instr.setAutoDraw(False)
                
                # *review3_multi_question* updates
                
                # if review3_multi_question is starting this frame...
                if review3_multi_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_question.frameNStart = frameN  # exact frame index
                    review3_multi_question.tStart = t  # local t and not account for scr refresh
                    review3_multi_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_question.started')
                    # update status
                    review3_multi_question.status = STARTED
                    review3_multi_question.setAutoDraw(True)
                
                # if review3_multi_question is active this frame...
                if review3_multi_question.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_question is stopping this frame...
                if review3_multi_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_question.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_question.tStop = t  # not accounting for scr refresh
                        review3_multi_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_question.stopped')
                        # update status
                        review3_multi_question.status = FINISHED
                        review3_multi_question.setAutoDraw(False)
                
                # *review3_multi_response_inst* updates
                
                # if review3_multi_response_inst is starting this frame...
                if review3_multi_response_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_response_inst.frameNStart = frameN  # exact frame index
                    review3_multi_response_inst.tStart = t  # local t and not account for scr refresh
                    review3_multi_response_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_response_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_response_inst.started')
                    # update status
                    review3_multi_response_inst.status = STARTED
                    review3_multi_response_inst.setAutoDraw(True)
                
                # if review3_multi_response_inst is active this frame...
                if review3_multi_response_inst.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_response_inst is stopping this frame...
                if review3_multi_response_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_response_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_response_inst.tStop = t  # not accounting for scr refresh
                        review3_multi_response_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_response_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_response_inst.stopped')
                        # update status
                        review3_multi_response_inst.status = FINISHED
                        review3_multi_response_inst.setAutoDraw(False)
                
                # *review3_multi_response* updates
                
                # if review3_multi_response is starting this frame...
                if review3_multi_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_response.frameNStart = frameN  # exact frame index
                    review3_multi_response.tStart = t  # local t and not account for scr refresh
                    review3_multi_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_response.started')
                    # update status
                    review3_multi_response.status = STARTED
                    review3_multi_response.setAutoDraw(True)
                
                # if review3_multi_response is active this frame...
                if review3_multi_response.status == STARTED:
                    current_texts = update_textbox(review3_multi_response)
                    review3_multi_response.text = current_texts
                    # review3_multi_response.setText(current_texts)
                    
                
                # if review3_multi_response is stopping this frame...
                if review3_multi_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_response.tStop = t  # not accounting for scr refresh
                        review3_multi_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_response.stopped')
                        # update status
                        review3_multi_response.status = FINISHED
                        review3_multi_response.setAutoDraw(False)
                
                # *review3_multi_feedback* updates
                
                # if review3_multi_feedback is starting this frame...
                if review3_multi_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review3_multi_feedback.frameNStart = frameN  # exact frame index
                    review3_multi_feedback.tStart = t  # local t and not account for scr refresh
                    review3_multi_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review3_multi_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review3_multi_feedback.started')
                    # update status
                    review3_multi_feedback.status = STARTED
                    review3_multi_feedback.setAutoDraw(True)
                
                # if review3_multi_feedback is active this frame...
                if review3_multi_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review3_multi_feedback is stopping this frame...
                if review3_multi_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review3_multi_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review3_multi_feedback.tStop = t  # not accounting for scr refresh
                        review3_multi_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review3_multi_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review3_multi_feedback.stopped')
                        # update status
                        review3_multi_feedback.status = FINISHED
                        review3_multi_feedback.setAutoDraw(False)
                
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
                for thisComponent in review3_multiComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review3_multi" ---
            for thisComponent in review3_multiComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review3_multi.stopped', globalClock.getTime(format='float'))
            review3_multi_trials.addData('review3_multi_response.text',review3_multi_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review3_multi_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review3_multi_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review3_multi_intervalComponents = [r3_multi_interval]
            for thisComponent in review3_multi_intervalComponents:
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
            
            # --- Run Routine "review3_multi_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r3_multi_interval* updates
                
                # if r3_multi_interval is starting this frame...
                if r3_multi_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r3_multi_interval.frameNStart = frameN  # exact frame index
                    r3_multi_interval.tStart = t  # local t and not account for scr refresh
                    r3_multi_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r3_multi_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r3_multi_interval.started')
                    # update status
                    r3_multi_interval.status = STARTED
                    r3_multi_interval.setAutoDraw(True)
                
                # if r3_multi_interval is active this frame...
                if r3_multi_interval.status == STARTED:
                    # update params
                    pass
                
                # if r3_multi_interval is stopping this frame...
                if r3_multi_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r3_multi_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r3_multi_interval.tStop = t  # not accounting for scr refresh
                        r3_multi_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r3_multi_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r3_multi_interval.stopped')
                        # update status
                        r3_multi_interval.status = FINISHED
                        r3_multi_interval.setAutoDraw(False)
                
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
                for thisComponent in review3_multi_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review3_multi_interval" ---
            for thisComponent in review3_multi_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review3_multi_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review3_multi_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review3_multi_trials'
    
    if str(expInfo['group']) == '1':
        runReview3_start1(instruct_texts, instruct_text_color)
        runReview3_single(combined_list_of_dicts[0])
        runReview3_start2(review_instruct_sentences[2],'yellow')
        runReview3_multi(combined_list_of_dicts[1], 'perceptual')

    if str(expInfo['group']) == '2':
        runReview3_start1(instruct_texts, instruct_text_color)
        runReview3_single(combined_list_of_dicts[0])
        runReview3_start2(review_instruct_sentences[1],'blue')
        runReview3_multi(combined_list_of_dicts[1], 'semantic')

    if str(expInfo['group']) == '3':
        runReview3_start1(review_instruct_sentences[2],'yellow')
        runReview3_multi(combined_list_of_dicts[0], 'perceptual')
        runReview3_start2(instruct_texts, instruct_text_color)
        runReview3_single(combined_list_of_dicts[1])

    if str(expInfo['group']) == '4':
        runReview3_start1(review_instruct_sentences[1],'blue')
        runReview3_multi(combined_list_of_dicts[0], 'semantic')
        runReview3_start2(instruct_texts, instruct_text_color)
        runReview3_single(combined_list_of_dicts[1])
    
    # --- Prepare to start Routine "learning4_start" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('learning4_start.started', globalClock.getTime(format='float'))
    learning4_start_key.keys = []
    learning4_start_key.rt = []
    _learning4_start_key_allKeys = []
    # keep track of which components have finished
    learning4_startComponents = [learning4_break, learning4_instruct, learning4_start_key]
    for thisComponent in learning4_startComponents:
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
    
    # --- Run Routine "learning4_start" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *learning4_break* updates
        
        # if learning4_break is starting this frame...
        if learning4_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            learning4_break.frameNStart = frameN  # exact frame index
            learning4_break.tStart = t  # local t and not account for scr refresh
            learning4_break.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning4_break, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning4_break.started')
            # update status
            learning4_break.status = STARTED
            learning4_break.setAutoDraw(True)
        
        # if learning4_break is active this frame...
        if learning4_break.status == STARTED:
            # update params
            pass
        
        # if learning4_break is stopping this frame...
        if learning4_break.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > learning4_break.tStartRefresh + 60-frameTolerance:
                # keep track of stop time/frame for later
                learning4_break.tStop = t  # not accounting for scr refresh
                learning4_break.tStopRefresh = tThisFlipGlobal  # on global time
                learning4_break.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning4_break.stopped')
                # update status
                learning4_break.status = FINISHED
                learning4_break.setAutoDraw(False)
        
        # *learning4_instruct* updates
        
        # if learning4_instruct is starting this frame...
        if learning4_instruct.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            learning4_instruct.frameNStart = frameN  # exact frame index
            learning4_instruct.tStart = t  # local t and not account for scr refresh
            learning4_instruct.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning4_instruct, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning4_instruct.started')
            # update status
            learning4_instruct.status = STARTED
            learning4_instruct.setAutoDraw(True)
        
        # if learning4_instruct is active this frame...
        if learning4_instruct.status == STARTED:
            # update params
            pass
        
        # *learning4_start_key* updates
        waitOnFlip = False
        
        # if learning4_start_key is starting this frame...
        if learning4_start_key.status == NOT_STARTED and tThisFlip >= 60-frameTolerance:
            # keep track of start time/frame for later
            learning4_start_key.frameNStart = frameN  # exact frame index
            learning4_start_key.tStart = t  # local t and not account for scr refresh
            learning4_start_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(learning4_start_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'learning4_start_key.started')
            # update status
            learning4_start_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(learning4_start_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(learning4_start_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if learning4_start_key.status == STARTED and not waitOnFlip:
            theseKeys = learning4_start_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _learning4_start_key_allKeys.extend(theseKeys)
            if len(_learning4_start_key_allKeys):
                learning4_start_key.keys = _learning4_start_key_allKeys[-1].name  # just the last key pressed
                learning4_start_key.rt = _learning4_start_key_allKeys[-1].rt
                learning4_start_key.duration = _learning4_start_key_allKeys[-1].duration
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
        for thisComponent in learning4_startComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "learning4_start" ---
    for thisComponent in learning4_startComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('learning4_start.stopped', globalClock.getTime(format='float'))
    # check responses
    if learning4_start_key.keys in ['', [], None]:  # No response was made
        learning4_start_key.keys = None
    thisExp.addData('learning4_start_key.keys',learning4_start_key.keys)
    if learning4_start_key.keys != None:  # we had a response
        thisExp.addData('learning4_start_key.rt', learning4_start_key.rt)
        thisExp.addData('learning4_start_key.duration', learning4_start_key.duration)
    thisExp.nextEntry()
    # the Routine "learning4_start" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    shuffle(learning4_list)
    learning4 = learning4_list
    learning4_trials = data.TrialHandler(learning4,nReps=1.0, method='random',
        extraInfo=expInfo, originPath=-1,
        seed=None, name='learning4_trials')
    thisExp.addLoop(learning4_trials)  # add the loop to the experiment
    thisLearning4_trial = learning4_trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisLearning4_trial.rgb)
    if thisLearning4_trial != None:
        for paramName in thisLearning4_trial:
            globals()[paramName] = thisLearning4_trial[paramName]
    
    for thisLearning4_trial in learning4_trials:
        currentLoop = learning4_trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisLearning4_trial.rgb)
        if thisLearning4_trial != None:
            for paramName in thisLearning4_trial:
                globals()[paramName] = thisLearning4_trial[paramName]
        
        # --- Prepare to start Routine "learning4" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning4.started', globalClock.getTime(format='float'))
        learning4_scene.setImage('images/' + landscape + '.jpg')
        learning4_object.setImage('images/' + target + '1.jpg')
        # keep track of which components have finished
        learning4Components = [learning4_fix, learning4_scene, learning4_object]
        for thisComponent in learning4Components:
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
        
        # --- Run Routine "learning4" ---
        routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 4.5:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *learning4_fix* updates
            
            # if learning4_fix is starting this frame...
            if learning4_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                learning4_fix.frameNStart = frameN  # exact frame index
                learning4_fix.tStart = t  # local t and not account for scr refresh
                learning4_fix.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning4_fix, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning4_fix.started')
                # update status
                learning4_fix.status = STARTED
                learning4_fix.setAutoDraw(True)
            
            # if learning4_fix is active this frame...
            if learning4_fix.status == STARTED:
                # update params
                pass
            
            # if learning4_fix is stopping this frame...
            if learning4_fix.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning4_fix.tStartRefresh + 0.5-frameTolerance:
                    # keep track of stop time/frame for later
                    learning4_fix.tStop = t  # not accounting for scr refresh
                    learning4_fix.tStopRefresh = tThisFlipGlobal  # on global time
                    learning4_fix.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning4_fix.stopped')
                    # update status
                    learning4_fix.status = FINISHED
                    learning4_fix.setAutoDraw(False)
            
            # *learning4_scene* updates
            
            # if learning4_scene is starting this frame...
            if learning4_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning4_scene.frameNStart = frameN  # exact frame index
                learning4_scene.tStart = t  # local t and not account for scr refresh
                learning4_scene.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning4_scene, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning4_scene.started')
                # update status
                learning4_scene.status = STARTED
                learning4_scene.setAutoDraw(True)
            
            # if learning4_scene is active this frame...
            if learning4_scene.status == STARTED:
                # update params
                pass
            
            # if learning4_scene is stopping this frame...
            if learning4_scene.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning4_scene.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning4_scene.tStop = t  # not accounting for scr refresh
                    learning4_scene.tStopRefresh = tThisFlipGlobal  # on global time
                    learning4_scene.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning4_scene.stopped')
                    # update status
                    learning4_scene.status = FINISHED
                    learning4_scene.setAutoDraw(False)
            
            # *learning4_object* updates
            
            # if learning4_object is starting this frame...
            if learning4_object.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                # keep track of start time/frame for later
                learning4_object.frameNStart = frameN  # exact frame index
                learning4_object.tStart = t  # local t and not account for scr refresh
                learning4_object.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(learning4_object, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'learning4_object.started')
                # update status
                learning4_object.status = STARTED
                learning4_object.setAutoDraw(True)
            
            # if learning4_object is active this frame...
            if learning4_object.status == STARTED:
                # update params
                pass
            
            # if learning4_object is stopping this frame...
            if learning4_object.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > learning4_object.tStartRefresh + 4-frameTolerance:
                    # keep track of stop time/frame for later
                    learning4_object.tStop = t  # not accounting for scr refresh
                    learning4_object.tStopRefresh = tThisFlipGlobal  # on global time
                    learning4_object.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'learning4_object.stopped')
                    # update status
                    learning4_object.status = FINISHED
                    learning4_object.setAutoDraw(False)
            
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
            for thisComponent in learning4Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning4" ---
        for thisComponent in learning4Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning4.stopped', globalClock.getTime(format='float'))
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if routineForceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-4.500000)
        
        # --- Prepare to start Routine "learning4_interval" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('learning4_interval.started', globalClock.getTime(format='float'))
        # keep track of which components have finished
        learning4_intervalComponents = [l4_interval]
        for thisComponent in learning4_intervalComponents:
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
        
        # --- Run Routine "learning4_interval" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *l4_interval* updates
            
            # if l4_interval is starting this frame...
            if l4_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                l4_interval.frameNStart = frameN  # exact frame index
                l4_interval.tStart = t  # local t and not account for scr refresh
                l4_interval.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(l4_interval, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'l4_interval.started')
                # update status
                l4_interval.status = STARTED
                l4_interval.setAutoDraw(True)
            
            # if l4_interval is active this frame...
            if l4_interval.status == STARTED:
                # update params
                pass
            
            # if l4_interval is stopping this frame...
            if l4_interval.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > l4_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                    # keep track of stop time/frame for later
                    l4_interval.tStop = t  # not accounting for scr refresh
                    l4_interval.tStopRefresh = tThisFlipGlobal  # on global time
                    l4_interval.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'l4_interval.stopped')
                    # update status
                    l4_interval.status = FINISHED
                    l4_interval.setAutoDraw(False)
            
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
            for thisComponent in learning4_intervalComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "learning4_interval" ---
        for thisComponent in learning4_intervalComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('learning4_interval.stopped', globalClock.getTime(format='float'))
        # the Routine "learning4_interval" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'learning4_trials'
    
    def runReview4_start1(instruct_texts, instruct_text_color):
    # --- Prepare to start Routine "review4_start1" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review4_start1.started', globalClock.getTime(format='float'))
        review4_start_key1.keys = []
        review4_start_key1.rt = []
        _review4_start_key1_allKeys = []
        review4_start_instruct1.setText(instruct_texts)
        review4_start_instruct1.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review4_start1Components = [review4_start_instruct1, review4_start_key1]
        for thisComponent in review4_start1Components:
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
        
        # --- Run Routine "review4_start1" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review4_start_instruct1* updates
            
            # if review4_start_instruct1 is starting this frame...
            if review4_start_instruct1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review4_start_instruct1.frameNStart = frameN  # exact frame index
                review4_start_instruct1.tStart = t  # local t and not account for scr refresh
                review4_start_instruct1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review4_start_instruct1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review4_start_instruct1.started')
                # update status
                review4_start_instruct1.status = STARTED
                review4_start_instruct1.setAutoDraw(True)
            
            # if review4_start_instruct1 is active this frame...
            if review4_start_instruct1.status == STARTED:
                # update params
                pass
            
            # *review4_start_key1* updates
            waitOnFlip = False
            
            # if review4_start_key1 is starting this frame...
            if review4_start_key1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review4_start_key1.frameNStart = frameN  # exact frame index
                review4_start_key1.tStart = t  # local t and not account for scr refresh
                review4_start_key1.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review4_start_key1, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review4_start_key1.started')
                # update status
                review4_start_key1.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review4_start_key1.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review4_start_key1.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review4_start_key1.status == STARTED and not waitOnFlip:
                theseKeys = review4_start_key1.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review4_start_key1_allKeys.extend(theseKeys)
                if len(_review4_start_key1_allKeys):
                    review4_start_key1.keys = _review4_start_key1_allKeys[-1].name  # just the last key pressed
                    review4_start_key1.rt = _review4_start_key1_allKeys[-1].rt
                    review4_start_key1.duration = _review4_start_key1_allKeys[-1].duration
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
            for thisComponent in review4_start1Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review4_start1" ---
        for thisComponent in review4_start1Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review4_start1.stopped', globalClock.getTime(format='float'))
        # check responses
        if review4_start_key1.keys in ['', [], None]:  # No response was made
            review4_start_key1.keys = None
        thisExp.addData('review4_start_key1.keys',review4_start_key1.keys)
        if review4_start_key1.keys != None:  # we had a response
            thisExp.addData('review4_start_key1.rt', review4_start_key1.rt)
            thisExp.addData('review4_start_key1.duration', review4_start_key1.duration)
        thisExp.nextEntry()
        # the Routine "review4_start1" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    
    def runReview4_multi(list,type):
    # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review4_multi_trials = data.TrialHandler(list, nReps=1.0, method='random',
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review4_multi_trials')
        thisExp.addLoop(review4_multi_trials)  # add the loop to the experiment
        thisReview4_multi_trial = review4_multi_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview4_multi_trial.rgb)
        if thisReview4_multi_trial != None:
            for paramName in thisReview4_multi_trial:
                globals()[paramName] = thisReview4_multi_trial[paramName]
        
        for thisReview4_multi_trial in review4_multi_trials:
            currentLoop = review4_multi_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview4_multi_trial.rgb)
            if thisReview4_multi_trial != None:
                for paramName in thisReview4_multi_trial:
                    globals()[paramName] = thisReview4_multi_trial[paramName]
            
            # --- Prepare to start Routine "review_4_multi" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review_4_multi.started', globalClock.getTime(format='float'))
            review4_multi_scene.setImage('images/' + landscape + '.jpg')
            review4_multi_response.reset()
            review4_multi_feedback.setImage('images/' + target + '1.jpg')
            if type == 'semantic':
                review4_multi_cue.setImage('images/' + semantic + '1.jpg')
                review4_multi_cue_inst.setColor('blue', colorSpace='rgb')
                review4_multi_cue_inst.setText('semantically related')
            if type == 'perceptual':
                review4_multi_cue.setImage('images/' + perceptual + '1.jpg')
                review4_multi_cue_inst.setColor('yellow', colorSpace='rgb')
                review4_multi_cue_inst.setText('looks similar')
            # keep track of which components have finished
            review_4_multiComponents = [review4_multi_fix, review4_multi_scene, review4_multi_cue, review4_multi_cue_inst, review4_multi_question, review4_multi_response_inst, review4_multi_response, review4_multi_feedback]
            for thisComponent in review_4_multiComponents:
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
            
            # --- Run Routine "review_4_multi" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review4_multi_fix* updates
                
                # if review4_multi_fix is starting this frame...
                if review4_multi_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_fix.frameNStart = frameN  # exact frame index
                    review4_multi_fix.tStart = t  # local t and not account for scr refresh
                    review4_multi_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_fix.started')
                    # update status
                    review4_multi_fix.status = STARTED
                    review4_multi_fix.setAutoDraw(True)
                
                # if review4_multi_fix is active this frame...
                if review4_multi_fix.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_fix is stopping this frame...
                if review4_multi_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_fix.tStop = t  # not accounting for scr refresh
                        review4_multi_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_fix.stopped')
                        # update status
                        review4_multi_fix.status = FINISHED
                        review4_multi_fix.setAutoDraw(False)
                
                # *review4_multi_scene* updates
                
                # if review4_multi_scene is starting this frame...
                if review4_multi_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_scene.frameNStart = frameN  # exact frame index
                    review4_multi_scene.tStart = t  # local t and not account for scr refresh
                    review4_multi_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_scene.started')
                    # update status
                    review4_multi_scene.status = STARTED
                    review4_multi_scene.setAutoDraw(True)
                
                # if review4_multi_scene is active this frame...
                if review4_multi_scene.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_scene is stopping this frame...
                if review4_multi_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_scene.tStop = t  # not accounting for scr refresh
                        review4_multi_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_scene.stopped')
                        # update status
                        review4_multi_scene.status = FINISHED
                        review4_multi_scene.setAutoDraw(False)
                
                # *review4_multi_cue* updates
                
                # if review4_multi_cue is starting this frame...
                if review4_multi_cue.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_cue.frameNStart = frameN  # exact frame index
                    review4_multi_cue.tStart = t  # local t and not account for scr refresh
                    review4_multi_cue.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_cue, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_cue.started')
                    # update status
                    review4_multi_cue.status = STARTED
                    review4_multi_cue.setAutoDraw(True)
                
                # if review4_multi_cue is active this frame...
                if review4_multi_cue.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_cue is stopping this frame...
                if review4_multi_cue.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_cue.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_cue.tStop = t  # not accounting for scr refresh
                        review4_multi_cue.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_cue.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_cue.stopped')
                        # update status
                        review4_multi_cue.status = FINISHED
                        review4_multi_cue.setAutoDraw(False)
                
                # *review4_multi_cue_inst* updates
                
                # if review4_multi_cue_inst is starting this frame...
                if review4_multi_cue_inst.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_cue_inst.frameNStart = frameN  # exact frame index
                    review4_multi_cue_inst.tStart = t  # local t and not account for scr refresh
                    review4_multi_cue_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_cue_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_cue_inst.started')
                    # update status
                    review4_multi_cue_inst.status = STARTED
                    review4_multi_cue_inst.setAutoDraw(True)
                
                # if review4_multi_cue_inst is active this frame...
                if review4_multi_cue_inst.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_cue_inst is stopping this frame...
                if review4_multi_cue_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_cue_inst.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_cue_inst.tStop = t  # not accounting for scr refresh
                        review4_multi_cue_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_cue_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_cue_inst.stopped')
                        # update status
                        review4_multi_cue_inst.status = FINISHED
                        review4_multi_cue_inst.setAutoDraw(False)
                
                # *review4_multi_question* updates
                
                # if review4_multi_question is starting this frame...
                if review4_multi_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_question.frameNStart = frameN  # exact frame index
                    review4_multi_question.tStart = t  # local t and not account for scr refresh
                    review4_multi_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_question.started')
                    # update status
                    review4_multi_question.status = STARTED
                    review4_multi_question.setAutoDraw(True)
                
                # if review4_multi_question is active this frame...
                if review4_multi_question.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_question is stopping this frame...
                if review4_multi_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_question.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_question.tStop = t  # not accounting for scr refresh
                        review4_multi_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_question.stopped')
                        # update status
                        review4_multi_question.status = FINISHED
                        review4_multi_question.setAutoDraw(False)
                
                # *review4_multi_response_inst* updates
                
                # if review4_multi_response_inst is starting this frame...
                if review4_multi_response_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_response_inst.frameNStart = frameN  # exact frame index
                    review4_multi_response_inst.tStart = t  # local t and not account for scr refresh
                    review4_multi_response_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_response_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_response_inst.started')
                    # update status
                    review4_multi_response_inst.status = STARTED
                    review4_multi_response_inst.setAutoDraw(True)
                
                # if review4_multi_response_inst is active this frame...
                if review4_multi_response_inst.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_response_inst is stopping this frame...
                if review4_multi_response_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_response_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_response_inst.tStop = t  # not accounting for scr refresh
                        review4_multi_response_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_response_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_response_inst.stopped')
                        # update status
                        review4_multi_response_inst.status = FINISHED
                        review4_multi_response_inst.setAutoDraw(False)
                
                # *review4_multi_response* updates
                
                # if review4_multi_response is starting this frame...
                if review4_multi_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_response.frameNStart = frameN  # exact frame index
                    review4_multi_response.tStart = t  # local t and not account for scr refresh
                    review4_multi_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_response.started')
                    # update status
                    review4_multi_response.status = STARTED
                    review4_multi_response.setAutoDraw(True)
                
                # if review4_multi_response is active this frame...
                if review4_multi_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review4_multi_response)
                    review4_multi_response.text = current_texts
                    # review4_multi_response.setText(current_texts)
                   
                
                # if review4_multi_response is stopping this frame...
                if review4_multi_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_response.tStop = t  # not accounting for scr refresh
                        review4_multi_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_response.stopped')
                        # update status
                        review4_multi_response.status = FINISHED
                        review4_multi_response.setAutoDraw(False)
                
                # *review4_multi_feedback* updates
                
                # if review4_multi_feedback is starting this frame...
                if review4_multi_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_multi_feedback.frameNStart = frameN  # exact frame index
                    review4_multi_feedback.tStart = t  # local t and not account for scr refresh
                    review4_multi_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_multi_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_multi_feedback.started')
                    # update status
                    review4_multi_feedback.status = STARTED
                    review4_multi_feedback.setAutoDraw(True)
                
                # if review4_multi_feedback is active this frame...
                if review4_multi_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review4_multi_feedback is stopping this frame...
                if review4_multi_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_multi_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_multi_feedback.tStop = t  # not accounting for scr refresh
                        review4_multi_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_multi_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_multi_feedback.stopped')
                        # update status
                        review4_multi_feedback.status = FINISHED
                        review4_multi_feedback.setAutoDraw(False)
                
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
                for thisComponent in review_4_multiComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review_4_multi" ---
            for thisComponent in review_4_multiComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review_4_multi.stopped', globalClock.getTime(format='float'))
            review4_multi_trials.addData('review4_multi_response.text',review4_multi_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review4_multi_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review4_multi_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review4_multi_intervalComponents = [r4_multi_interval]
            for thisComponent in review4_multi_intervalComponents:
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
            
            # --- Run Routine "review4_multi_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r4_multi_interval* updates
                
                # if r4_multi_interval is starting this frame...
                if r4_multi_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r4_multi_interval.frameNStart = frameN  # exact frame index
                    r4_multi_interval.tStart = t  # local t and not account for scr refresh
                    r4_multi_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r4_multi_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r4_multi_interval.started')
                    # update status
                    r4_multi_interval.status = STARTED
                    r4_multi_interval.setAutoDraw(True)
                
                # if r4_multi_interval is active this frame...
                if r4_multi_interval.status == STARTED:
                    # update params
                    pass
                
                # if r4_multi_interval is stopping this frame...
                if r4_multi_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r4_multi_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r4_multi_interval.tStop = t  # not accounting for scr refresh
                        r4_multi_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r4_multi_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r4_multi_interval.stopped')
                        # update status
                        r4_multi_interval.status = FINISHED
                        r4_multi_interval.setAutoDraw(False)
                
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
                for thisComponent in review4_multi_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review4_multi_interval" ---
            for thisComponent in review4_multi_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review4_multi_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review4_multi_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review4_multi_trials'
    
    def runReview4_start2(instruct_texts, instruct_text_color):
    
        # --- Prepare to start Routine "review4_start2" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('review4_start2.started', globalClock.getTime(format='float'))
        review4_start_key2.keys = []
        review4_start_key2.rt = []
        _review4_start_key2_allKeys = []
        review4_start_instruct2.setText(instruct_texts)
        review4_start_instruct2.setColor(instruct_text_color, colorSpace = 'rgb')
        # keep track of which components have finished
        review4_start2Components = [review4_start_instruct2, review4_start_key2]
        for thisComponent in review4_start2Components:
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
        
        # --- Run Routine "review4_start2" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *review4_start_instruct2* updates
            
            # if review4_start_instruct2 is starting this frame...
            if review4_start_instruct2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review4_start_instruct2.frameNStart = frameN  # exact frame index
                review4_start_instruct2.tStart = t  # local t and not account for scr refresh
                review4_start_instruct2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review4_start_instruct2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review4_start_instruct2.started')
                # update status
                review4_start_instruct2.status = STARTED
                review4_start_instruct2.setAutoDraw(True)
            
            # if review4_start_instruct2 is active this frame...
            if review4_start_instruct2.status == STARTED:
                # update params
                pass
            
            # *review4_start_key2* updates
            waitOnFlip = False
            
            # if review4_start_key2 is starting this frame...
            if review4_start_key2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                review4_start_key2.frameNStart = frameN  # exact frame index
                review4_start_key2.tStart = t  # local t and not account for scr refresh
                review4_start_key2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(review4_start_key2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'review4_start_key2.started')
                # update status
                review4_start_key2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(review4_start_key2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(review4_start_key2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if review4_start_key2.status == STARTED and not waitOnFlip:
                theseKeys = review4_start_key2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _review4_start_key2_allKeys.extend(theseKeys)
                if len(_review4_start_key2_allKeys):
                    review4_start_key2.keys = _review4_start_key2_allKeys[-1].name  # just the last key pressed
                    review4_start_key2.rt = _review4_start_key2_allKeys[-1].rt
                    review4_start_key2.duration = _review4_start_key2_allKeys[-1].duration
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
            for thisComponent in review4_start2Components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "review4_start2" ---
        for thisComponent in review4_start2Components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('review4_start2.stopped', globalClock.getTime(format='float'))
        # check responses
        if review4_start_key2.keys in ['', [], None]:  # No response was made
            review4_start_key2.keys = None
        thisExp.addData('review4_start_key2.keys',review4_start_key2.keys)
        if review4_start_key2.keys != None:  # we had a response
            thisExp.addData('review4_start_key2.rt', review4_start_key2.rt)
            thisExp.addData('review4_start_key2.duration', review4_start_key2.duration)
        thisExp.nextEntry()
        # the Routine "review4_start2" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    
    def runReview4_single(list):    
        # set up handler to look after randomisation of conditions etc
        shuffle(list)
        list = list
        review4_single_trials = data.TrialHandler(list, nReps=1.0, method='random',
            extraInfo=expInfo, originPath=-1,
            seed=None, name='review4_single_trials')
        thisExp.addLoop(review4_single_trials)  # add the loop to the experiment
        thisReview4_single_trial = review4_single_trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisReview4_single_trial.rgb)
        if thisReview4_single_trial != None:
            for paramName in thisReview4_single_trial:
                globals()[paramName] = thisReview4_single_trial[paramName]
        
        for thisReview4_single_trial in review4_single_trials:
            currentLoop = review4_single_trials
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
            )
            # abbreviate parameter names if possible (e.g. rgb = thisReview4_single_trial.rgb)
            if thisReview4_single_trial != None:
                for paramName in thisReview4_single_trial:
                    globals()[paramName] = thisReview4_single_trial[paramName]
            
            # --- Prepare to start Routine "review4_single" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review4_single.started', globalClock.getTime(format='float'))
            review4_single_scene.setImage('images/' + landscape + '.jpg')
            review4_single_response.reset()
            review4_single_feedback.setImage('images/' + target + '1.jpg')
            # keep track of which components have finished
            review4_singleComponents = [review4_single_fix, review4_single_scene, review4_single_question, review4_single_response_inst, review4_single_response, review4_single_feedback]
            for thisComponent in review4_singleComponents:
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
            
            # --- Run Routine "review4_single" ---
            routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 16.5:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *review4_single_fix* updates
                
                # if review4_single_fix is starting this frame...
                if review4_single_fix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    review4_single_fix.frameNStart = frameN  # exact frame index
                    review4_single_fix.tStart = t  # local t and not account for scr refresh
                    review4_single_fix.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_single_fix, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_single_fix.started')
                    # update status
                    review4_single_fix.status = STARTED
                    review4_single_fix.setAutoDraw(True)
                
                # if review4_single_fix is active this frame...
                if review4_single_fix.status == STARTED:
                    # update params
                    pass
                
                # if review4_single_fix is stopping this frame...
                if review4_single_fix.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_single_fix.tStartRefresh + 0.5-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_single_fix.tStop = t  # not accounting for scr refresh
                        review4_single_fix.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_single_fix.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_single_fix.stopped')
                        # update status
                        review4_single_fix.status = FINISHED
                        review4_single_fix.setAutoDraw(False)
                
                # *review4_single_scene* updates
                
                # if review4_single_scene is starting this frame...
                if review4_single_scene.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_single_scene.frameNStart = frameN  # exact frame index
                    review4_single_scene.tStart = t  # local t and not account for scr refresh
                    review4_single_scene.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_single_scene, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_single_scene.started')
                    # update status
                    review4_single_scene.status = STARTED
                    review4_single_scene.setAutoDraw(True)
                
                # if review4_single_scene is active this frame...
                if review4_single_scene.status == STARTED:
                    # update params
                    pass
                
                # if review4_single_scene is stopping this frame...
                if review4_single_scene.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_single_scene.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_single_scene.tStop = t  # not accounting for scr refresh
                        review4_single_scene.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_single_scene.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_single_scene.stopped')
                        # update status
                        review4_single_scene.status = FINISHED
                        review4_single_scene.setAutoDraw(False)
                
                # *review4_single_question* updates
                
                # if review4_single_question is starting this frame...
                if review4_single_question.status == NOT_STARTED and tThisFlip >= 0.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_single_question.frameNStart = frameN  # exact frame index
                    review4_single_question.tStart = t  # local t and not account for scr refresh
                    review4_single_question.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_single_question, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_single_question.started')
                    # update status
                    review4_single_question.status = STARTED
                    review4_single_question.setAutoDraw(True)
                
                # if review4_single_question is active this frame...
                if review4_single_question.status == STARTED:
                    # update params
                    pass
                
                # if review4_single_question is stopping this frame...
                if review4_single_question.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_single_question.tStartRefresh + 4-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_single_question.tStop = t  # not accounting for scr refresh
                        review4_single_question.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_single_question.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_single_question.stopped')
                        # update status
                        review4_single_question.status = FINISHED
                        review4_single_question.setAutoDraw(False)
                
                # *review4_single_response_inst* updates
                
                # if review4_single_response_inst is starting this frame...
                if review4_single_response_inst.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_single_response_inst.frameNStart = frameN  # exact frame index
                    review4_single_response_inst.tStart = t  # local t and not account for scr refresh
                    review4_single_response_inst.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_single_response_inst, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_single_response_inst.started')
                    # update status
                    review4_single_response_inst.status = STARTED
                    review4_single_response_inst.setAutoDraw(True)
                
                # if review4_single_response_inst is active this frame...
                if review4_single_response_inst.status == STARTED:
                    # update params
                    pass
                
                # if review4_single_response_inst is stopping this frame...
                if review4_single_response_inst.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_single_response_inst.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_single_response_inst.tStop = t  # not accounting for scr refresh
                        review4_single_response_inst.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_single_response_inst.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_single_response_inst.stopped')
                        # update status
                        review4_single_response_inst.status = FINISHED
                        review4_single_response_inst.setAutoDraw(False)
                
                # *review4_single_response* updates
                
                # if review4_single_response is starting this frame...
                if review4_single_response.status == NOT_STARTED and tThisFlip >= 4.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_single_response.frameNStart = frameN  # exact frame index
                    review4_single_response.tStart = t  # local t and not account for scr refresh
                    review4_single_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_single_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_single_response.started')
                    # update status
                    review4_single_response.status = STARTED
                    review4_single_response.setAutoDraw(True)
                
                # if review4_single_response is active this frame...
                if review4_single_response.status == STARTED:
                    # update params
                    current_texts = update_textbox(review4_single_response)
                    review4_single_response.text = current_texts
                    # review4_single_response.setText(current_texts)
                    
                
                # if review4_single_response is stopping this frame...
                if review4_single_response.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_single_response.tStartRefresh + 10-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_single_response.tStop = t  # not accounting for scr refresh
                        review4_single_response.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_single_response.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_single_response.stopped')
                        # update status
                        review4_single_response.status = FINISHED
                        review4_single_response.setAutoDraw(False)
                
                # *review4_single_feedback* updates
                
                # if review4_single_feedback is starting this frame...
                if review4_single_feedback.status == NOT_STARTED and tThisFlip >= 14.5-frameTolerance:
                    # keep track of start time/frame for later
                    review4_single_feedback.frameNStart = frameN  # exact frame index
                    review4_single_feedback.tStart = t  # local t and not account for scr refresh
                    review4_single_feedback.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(review4_single_feedback, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'review4_single_feedback.started')
                    # update status
                    review4_single_feedback.status = STARTED
                    review4_single_feedback.setAutoDraw(True)
                
                # if review4_single_feedback is active this frame...
                if review4_single_feedback.status == STARTED:
                    # update params
                    pass
                
                # if review4_single_feedback is stopping this frame...
                if review4_single_feedback.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > review4_single_feedback.tStartRefresh + 2-frameTolerance:
                        # keep track of stop time/frame for later
                        review4_single_feedback.tStop = t  # not accounting for scr refresh
                        review4_single_feedback.tStopRefresh = tThisFlipGlobal  # on global time
                        review4_single_feedback.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'review4_single_feedback.stopped')
                        # update status
                        review4_single_feedback.status = FINISHED
                        review4_single_feedback.setAutoDraw(False)
                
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
                for thisComponent in review4_singleComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review4_single" ---
            for thisComponent in review4_singleComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review4_single.stopped', globalClock.getTime(format='float'))
            review4_single_trials.addData('review4_single_response.text',review4_single_response.text)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-16.500000)
            
            # --- Prepare to start Routine "review4_single_interval" ---
            continueRoutine = True
            # update component parameters for each repeat
            thisExp.addData('review4_single_interval.started', globalClock.getTime(format='float'))
            # keep track of which components have finished
            review4_single_intervalComponents = [r4_single_interval]
            for thisComponent in review4_single_intervalComponents:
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
            
            # --- Run Routine "review4_single_interval" ---
            routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *r4_single_interval* updates
                
                # if r4_single_interval is starting this frame...
                if r4_single_interval.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    r4_single_interval.frameNStart = frameN  # exact frame index
                    r4_single_interval.tStart = t  # local t and not account for scr refresh
                    r4_single_interval.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(r4_single_interval, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'r4_single_interval.started')
                    # update status
                    r4_single_interval.status = STARTED
                    r4_single_interval.setAutoDraw(True)
                
                # if r4_single_interval is active this frame...
                if r4_single_interval.status == STARTED:
                    # update params
                    pass
                
                # if r4_single_interval is stopping this frame...
                if r4_single_interval.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > r4_single_interval.tStartRefresh + 0.75 + (random() * 0.5)-frameTolerance:
                        # keep track of stop time/frame for later
                        r4_single_interval.tStop = t  # not accounting for scr refresh
                        r4_single_interval.tStopRefresh = tThisFlipGlobal  # on global time
                        r4_single_interval.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'r4_single_interval.stopped')
                        # update status
                        r4_single_interval.status = FINISHED
                        r4_single_interval.setAutoDraw(False)
                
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
                for thisComponent in review4_single_intervalComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "review4_single_interval" ---
            for thisComponent in review4_single_intervalComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            thisExp.addData('review4_single_interval.stopped', globalClock.getTime(format='float'))
            # the Routine "review4_single_interval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
        # completed 1.0 repeats of 'review4_single_trials'
    
    if str(expInfo['group']) == '1':
        runReview4_start1(review_instruct_sentences[1],'blue')
        runReview4_multi(combined_list_of_dicts[2], 'semantic')

        runReview4_start2(instruct_texts, instruct_text_color)
        runReview4_single(combined_list_of_dicts[3])
    

    if str(expInfo['group']) == '2':
        runReview4_start1(review_instruct_sentences[2],'yellow')
        runReview4_multi(combined_list_of_dicts[2], 'perceptual')

        runReview4_start2(instruct_texts, instruct_text_color)
        runReview4_single(combined_list_of_dicts[3])


    if str(expInfo['group']) == '3':
        runReview4_start1(instruct_texts, instruct_text_color)
        runReview4_single(combined_list_of_dicts[2])

        runReview4_start2(review_instruct_sentences[1],'blue')
        runReview4_multi(combined_list_of_dicts[3], 'semantic')

    if str(expInfo['group']) == '4':
        runReview4_start1(instruct_texts, instruct_text_color)
        runReview4_single(combined_list_of_dicts[2])

        runReview4_start2(review_instruct_sentences[2],'yellow')
        runReview4_multi(combined_list_of_dicts[3], 'perceptual')


    # --- Prepare to start Routine "end_page" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('end_page.started', globalClock.getTime(format='float'))
    endpage_key.keys = []
    endpage_key.rt = []
    _endpage_key_allKeys = []
    # keep track of which components have finished
    end_pageComponents = [end_instruct, endpage_key]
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
    df['subject'] = str(expInfo['participant'])
    df['experiment'] = 'multiple_cue'
    df['group'] = str(expInfo['group'])
    df.to_csv('scene_object_pairs.csv', index=False)
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *end_instruct* updates
        
        # if end_instruct is starting this frame...
        if end_instruct.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            end_instruct.frameNStart = frameN  # exact frame index
            end_instruct.tStart = t  # local t and not account for scr refresh
            end_instruct.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(end_instruct, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'end_instruct.started')
            # update status
            end_instruct.status = STARTED
            end_instruct.setAutoDraw(True)
        
        # if end_instruct is active this frame...
        if end_instruct.status == STARTED:
            # update params
            pass
        
        # *endpage_key* updates
        waitOnFlip = False
        
        # if endpage_key is starting this frame...
        if endpage_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            endpage_key.frameNStart = frameN  # exact frame index
            endpage_key.tStart = t  # local t and not account for scr refresh
            endpage_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(endpage_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'endpage_key.started')
            # update status
            endpage_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(endpage_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(endpage_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if endpage_key.status == STARTED and not waitOnFlip:
            theseKeys = endpage_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _endpage_key_allKeys.extend(theseKeys)
            if len(_endpage_key_allKeys):
                endpage_key.keys = _endpage_key_allKeys[-1].name  # just the last key pressed
                endpage_key.rt = _endpage_key_allKeys[-1].rt
                endpage_key.duration = _endpage_key_allKeys[-1].duration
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
    # check responses
    if endpage_key.keys in ['', [], None]:  # No response was made
        endpage_key.keys = None
    thisExp.addData('endpage_key.keys',endpage_key.keys)
    if endpage_key.keys != None:  # we had a response
        thisExp.addData('endpage_key.rt', endpage_key.rt)
        thisExp.addData('endpage_key.duration', endpage_key.duration)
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
