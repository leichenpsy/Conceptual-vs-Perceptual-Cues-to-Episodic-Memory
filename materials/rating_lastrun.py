#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2024.1.4),
    on July 19, 2024, at 23:59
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

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2024.1.4'
expName = 'rating'  # from the Builder filename that created this script
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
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
        originPath='C:\\Users\\leich\\OneDrive - The Chinese University of Hong Kong\\materials\\rating_lastrun.py',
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
    if deviceManager.getDevice('key_resp') is None:
        # initialise key_resp
        key_resp = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp',
        )
    if deviceManager.getDevice('enter_trials') is None:
        # initialise enter_trials
        enter_trials = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='enter_trials',
        )
    if deviceManager.getDevice('close_experiment') is None:
        # initialise close_experiment
        close_experiment = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='close_experiment',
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
    
    # --- Initialize components for Routine "welcome" ---
    Welcome_instruction = visual.TextStim(win=win, name='Welcome_instruction',
        text="Thanks for helping me prepare the materials.\n\nIn the next session, you will see three pictures in each trial. The target picture is on the upper part on the screen and the two choice pictures are on the bottom part of the screen. You need to judge which of the two option picture is semantically or perceptually closer to the target picture.\n\nThe question is on the middle of the screen. You will see two types of the questions:\n\n1. 'Which of the below pictures is semantically closer to the above picture?' This question is marked with color blue.\n\n2. 'Which of the below pictures looks more similar to the above picture?' This question is marked with color yellow.\n\nPlease press 'Space' to see two examples.",
        font='Arial',
        pos=(0, 0), height=0.025, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp = keyboard.Keyboard(deviceName='key_resp')
    
    # --- Initialize components for Routine "Example" ---
    example_target = visual.ImageStim(
        win=win,
        name='example_target', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    example_semantic = visual.ImageStim(
        win=win,
        name='example_semantic', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=[0,0], size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    example_perceptual = visual.ImageStim(
        win=win,
        name='example_perceptual', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=[0,0], size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-3.0)
    example_question = visual.TextStim(win=win, name='example_question',
        text='',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-4.0);
    example_answer = visual.TextStim(win=win, name='example_answer',
        text='',
        font='Arial',
        pos=(0, -0.03), height=0.02, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    example_choice = event.Mouse(win=win)
    x, y = [None, None]
    example_choice.mouseClock = core.Clock()
    
    # --- Initialize components for Routine "prepare" ---
    # Run 'Begin Experiment' code from position_prepare
    import random
    total_trials_per_condition = 200
    # Create position lists
    position_a_list = [[-0.3, -0.2]] * total_trials_per_condition + [[0.3, -0.2]] * total_trials_per_condition
    position_b_list = [[0.3, -0.2]] * total_trials_per_condition + [[-0.3, -0.2]] * total_trials_per_condition
    
    # Shuffle the lists to randomize trial order
    combined = list(zip(position_a_list, position_b_list))
    random.shuffle(combined)
    position_a_list, position_b_list = zip(*combined)
    
    # Convert them back to lists
    position_a_list = list(position_a_list)
    position_b_list = list(position_b_list)
    instruction_prepare = visual.TextStim(win=win, name='instruction_prepare',
        text="You've completed the examples!\n\nIn the real trials, there are no feedback or correct answer on the screen.\n\nPlease press 'Space' to start the real trials.\n",
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    enter_trials = keyboard.Keyboard(deviceName='enter_trials')
    
    # --- Initialize components for Routine "trial" ---
    target_pic = visual.ImageStim(
        win=win,
        name='target_pic', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0.2), size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=0.0)
    perceptual = visual.ImageStim(
        win=win,
        name='perceptual', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=[0,0], size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    semantic = visual.ImageStim(
        win=win,
        name='semantic', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=[0,0], size=(0.3, 0.3),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-3.0)
    choice = event.Mouse(win=win)
    x, y = [None, None]
    choice.mouseClock = core.Clock()
    question = visual.TextStim(win=win, name='question',
        text='',
        font='Arial',
        pos=(0, 0), height=0.03, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-5.0);
    
    # --- Initialize components for Routine "wait" ---
    wait_instruction = visual.TextStim(win=win, name='wait_instruction',
        text="You've completed all the trials.\n\nThe data is being saved. Please don't close the window",
        font='Arial',
        pos=(0, 0), height=0.04, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    close_instruction = visual.TextStim(win=win, name='close_instruction',
        text="You may close the window now. Or press 'Space' to end the experiment.\n\nThanks again for your participation!",
        font='Arial',
        pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    close_experiment = keyboard.Keyboard(deviceName='close_experiment')
    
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
    key_resp.keys = []
    key_resp.rt = []
    _key_resp_allKeys = []
    # keep track of which components have finished
    welcomeComponents = [Welcome_instruction, key_resp]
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
        
        # *Welcome_instruction* updates
        
        # if Welcome_instruction is starting this frame...
        if Welcome_instruction.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            Welcome_instruction.frameNStart = frameN  # exact frame index
            Welcome_instruction.tStart = t  # local t and not account for scr refresh
            Welcome_instruction.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(Welcome_instruction, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'Welcome_instruction.started')
            # update status
            Welcome_instruction.status = STARTED
            Welcome_instruction.setAutoDraw(True)
        
        # if Welcome_instruction is active this frame...
        if Welcome_instruction.status == STARTED:
            # update params
            pass
        
        # *key_resp* updates
        
        # if key_resp is starting this frame...
        if key_resp.status == NOT_STARTED and t >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp.frameNStart = frameN  # exact frame index
            key_resp.tStart = t  # local t and not account for scr refresh
            key_resp.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp, 'tStartRefresh')  # time at next scr refresh
            # update status
            key_resp.status = STARTED
            # keyboard checking is just starting
            key_resp.clock.reset()  # now t=0
        if key_resp.status == STARTED:
            theseKeys = key_resp.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_allKeys.extend(theseKeys)
            if len(_key_resp_allKeys):
                key_resp.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                key_resp.rt = _key_resp_allKeys[-1].rt
                key_resp.duration = _key_resp_allKeys[-1].duration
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
    # Run 'End Routine' code from prepare_example
    example_correct_response = ['semantic','perceptual']
    
    example_questions = ['Which of the below pictures is semantically closer to the above picture?','Which of the below pictures looks more similar to the above picture?']
    example_colors = ['blue','yellow']
    example_positions1 = [[-0.3,-0.2],[0.3,-0.2]]
    example_positions2 = [[0.3,-0.2],[-0.3,-0.2]]
    correct_answers = ['speaker','umbrella']
    
    example_targets = ['microphone','mushroom']
    example_perceptuals = ['icecream','umbrella']
    example_semantics = ['speaker','potato']
    
    
    thisExp.nextEntry()
    # the Routine "welcome" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    two_examples = data.TrialHandler(nReps=1.0, method='sequential', 
        extraInfo=expInfo, originPath=-1,
        trialList=data.importConditions('examples.xlsx', selection='0:2'),
        seed=None, name='two_examples')
    thisExp.addLoop(two_examples)  # add the loop to the experiment
    thisTwo_example = two_examples.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTwo_example.rgb)
    if thisTwo_example != None:
        for paramName in thisTwo_example:
            globals()[paramName] = thisTwo_example[paramName]
    
    for thisTwo_example in two_examples:
        currentLoop = two_examples
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisTwo_example.rgb)
        if thisTwo_example != None:
            for paramName in thisTwo_example:
                globals()[paramName] = thisTwo_example[paramName]
        
        # --- Prepare to start Routine "Example" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('Example.started', globalClock.getTime(format='float'))
        # Run 'Begin Routine' code from example_params
        example_index = two_examples.thisN
        example_perceptual_pic = example_perceptuals[example_index]
        example_semantic_pic = example_semantics[example_index]
        correct_response = example_correct_response[example_index]
        example_perceptual_position = example_positions1[example_index]
        example_semantic_position = example_positions2[example_index]
        example_target_pic = example_targets[example_index]
        example_question_sentence = example_questions[example_index]
        example_font_color = example_colors[example_index]
        example_answer_word = correct_answers[example_index]
        
        example_answer_sentence = f'The correct answer is {example_answer_word}. Please click the picture of {example_answer_word}'
        example_target.setImage('images/' + example_target_pic + '1.jpg')
        example_semantic.setPos(example_semantic_position)
        example_semantic.setImage('images/' + example_semantic_pic + '1.jpg')
        example_perceptual.setPos(example_perceptual_position)
        example_perceptual.setImage('images/' + example_perceptual_pic + '1.jpg')
        example_question.setColor(example_font_color, colorSpace='rgb')
        example_question.setText(example_question_sentence)
        example_answer.setColor(example_font_color, colorSpace='rgb')
        example_answer.setText(example_answer_sentence)
        # setup some python lists for storing info about the example_choice
        example_choice.x = []
        example_choice.y = []
        example_choice.leftButton = []
        example_choice.midButton = []
        example_choice.rightButton = []
        example_choice.time = []
        example_choice.clicked_name = []
        gotValidClick = False  # until a click is received
        # keep track of which components have finished
        ExampleComponents = [example_target, example_semantic, example_perceptual, example_question, example_answer, example_choice]
        for thisComponent in ExampleComponents:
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
        
        # --- Run Routine "Example" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # Run 'Each Frame' code from example_params
            if example_choice.isPressedIn(example_semantic):
                if correct_response == 'semantic':
                    continueRoutine = False  # End the routine on correct click
                    
            elif example_choice.isPressedIn(example_perceptual):
                if correct_response == 'perceptual':
                    continueRoutine = False
                    
            
            # *example_target* updates
            
            # if example_target is starting this frame...
            if example_target.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_target.frameNStart = frameN  # exact frame index
                example_target.tStart = t  # local t and not account for scr refresh
                example_target.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_target, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_target.started')
                # update status
                example_target.status = STARTED
                example_target.setAutoDraw(True)
            
            # if example_target is active this frame...
            if example_target.status == STARTED:
                # update params
                pass
            
            # *example_semantic* updates
            
            # if example_semantic is starting this frame...
            if example_semantic.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_semantic.frameNStart = frameN  # exact frame index
                example_semantic.tStart = t  # local t and not account for scr refresh
                example_semantic.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_semantic, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_semantic.started')
                # update status
                example_semantic.status = STARTED
                example_semantic.setAutoDraw(True)
            
            # if example_semantic is active this frame...
            if example_semantic.status == STARTED:
                # update params
                pass
            
            # *example_perceptual* updates
            
            # if example_perceptual is starting this frame...
            if example_perceptual.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_perceptual.frameNStart = frameN  # exact frame index
                example_perceptual.tStart = t  # local t and not account for scr refresh
                example_perceptual.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_perceptual, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_perceptual.started')
                # update status
                example_perceptual.status = STARTED
                example_perceptual.setAutoDraw(True)
            
            # if example_perceptual is active this frame...
            if example_perceptual.status == STARTED:
                # update params
                pass
            
            # *example_question* updates
            
            # if example_question is starting this frame...
            if example_question.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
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
            
            # *example_answer* updates
            
            # if example_answer is starting this frame...
            if example_answer.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_answer.frameNStart = frameN  # exact frame index
                example_answer.tStart = t  # local t and not account for scr refresh
                example_answer.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_answer, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'example_answer.started')
                # update status
                example_answer.status = STARTED
                example_answer.setAutoDraw(True)
            
            # if example_answer is active this frame...
            if example_answer.status == STARTED:
                # update params
                pass
            # *example_choice* updates
            
            # if example_choice is starting this frame...
            if example_choice.status == NOT_STARTED and t >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                example_choice.frameNStart = frameN  # exact frame index
                example_choice.tStart = t  # local t and not account for scr refresh
                example_choice.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(example_choice, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.addData('example_choice.started', t)
                # update status
                example_choice.status = STARTED
                example_choice.mouseClock.reset()
                prevButtonState = example_choice.getPressed()  # if button is down already this ISN'T a new click
            if example_choice.status == STARTED:  # only update if started and not finished!
                buttons = example_choice.getPressed()
                if buttons != prevButtonState:  # button state changed?
                    prevButtonState = buttons
                    if sum(buttons) > 0:  # state changed to a new click
                        # check if the mouse was inside our 'clickable' objects
                        gotValidClick = False
                        clickableList = environmenttools.getFromNames([example_semantic,example_perceptual], namespace=locals())
                        for obj in clickableList:
                            # is this object clicked on?
                            if obj.contains(example_choice):
                                gotValidClick = True
                                example_choice.clicked_name.append(obj.name)
                        if gotValidClick:
                            x, y = example_choice.getPos()
                            example_choice.x.append(x)
                            example_choice.y.append(y)
                            buttons = example_choice.getPressed()
                            example_choice.leftButton.append(buttons[0])
                            example_choice.midButton.append(buttons[1])
                            example_choice.rightButton.append(buttons[2])
                            example_choice.time.append(example_choice.mouseClock.getTime())
                        
                        continueRoutine = False  # end routine on response
            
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
            for thisComponent in ExampleComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "Example" ---
        for thisComponent in ExampleComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('Example.stopped', globalClock.getTime(format='float'))
        # store data for two_examples (TrialHandler)
        two_examples.addData('example_choice.x', example_choice.x)
        two_examples.addData('example_choice.y', example_choice.y)
        two_examples.addData('example_choice.leftButton', example_choice.leftButton)
        two_examples.addData('example_choice.midButton', example_choice.midButton)
        two_examples.addData('example_choice.rightButton', example_choice.rightButton)
        two_examples.addData('example_choice.time', example_choice.time)
        two_examples.addData('example_choice.clicked_name', example_choice.clicked_name)
        # the Routine "Example" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    # completed 1.0 repeats of 'two_examples'
    
    
    # --- Prepare to start Routine "prepare" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('prepare.started', globalClock.getTime(format='float'))
    # Run 'Begin Routine' code from position_prepare
    
    
    enter_trials.keys = []
    enter_trials.rt = []
    _enter_trials_allKeys = []
    # keep track of which components have finished
    prepareComponents = [instruction_prepare, enter_trials]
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
        
        # *instruction_prepare* updates
        
        # if instruction_prepare is starting this frame...
        if instruction_prepare.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            instruction_prepare.frameNStart = frameN  # exact frame index
            instruction_prepare.tStart = t  # local t and not account for scr refresh
            instruction_prepare.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(instruction_prepare, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'instruction_prepare.started')
            # update status
            instruction_prepare.status = STARTED
            instruction_prepare.setAutoDraw(True)
        
        # if instruction_prepare is active this frame...
        if instruction_prepare.status == STARTED:
            # update params
            pass
        
        # *enter_trials* updates
        waitOnFlip = False
        
        # if enter_trials is starting this frame...
        if enter_trials.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            enter_trials.frameNStart = frameN  # exact frame index
            enter_trials.tStart = t  # local t and not account for scr refresh
            enter_trials.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(enter_trials, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'enter_trials.started')
            # update status
            enter_trials.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(enter_trials.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(enter_trials.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if enter_trials.status == STARTED and not waitOnFlip:
            theseKeys = enter_trials.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _enter_trials_allKeys.extend(theseKeys)
            if len(_enter_trials_allKeys):
                enter_trials.keys = _enter_trials_allKeys[-1].name  # just the last key pressed
                enter_trials.rt = _enter_trials_allKeys[-1].rt
                enter_trials.duration = _enter_trials_allKeys[-1].duration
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
    thisExp.addData('prepare.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "prepare" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    rating = data.TrialHandler(nReps=1.0, method='random', 
        extraInfo=expInfo, originPath=-1,
        trialList=data.importConditions('rating.xlsx', selection='0:5'),
        seed=None, name='rating')
    thisExp.addLoop(rating)  # add the loop to the experiment
    thisRating = rating.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisRating.rgb)
    if thisRating != None:
        for paramName in thisRating:
            globals()[paramName] = thisRating[paramName]
    
    for thisRating in rating:
        currentLoop = rating
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
        )
        # abbreviate parameter names if possible (e.g. rgb = thisRating.rgb)
        if thisRating != None:
            for paramName in thisRating:
                globals()[paramName] = thisRating[paramName]
        
        # --- Prepare to start Routine "trial" ---
        continueRoutine = True
        # update component parameters for each repeat
        thisExp.addData('trial.started', globalClock.getTime(format='float'))
        target_pic.setImage('images/' + target + '1.jpg')
        # Run 'Begin Routine' code from code
        trial_index = rating.thisN
        current_a_position = position_a_list[trial_index]
        current_b_position = position_b_list[trial_index]
        
        if trial_type == 'semantic':
            sentence = 'Which of the below pictures is semantically closer to the above picture?'
            text_color = 'blue'
            correct_answer = 'semantic'
        else: 
            sentence = 'Which of the below pictures looks more similar to the above picture?'
            text_color = 'yellow'
            correct_answer = 'perceptual'
        
        perceptual.setPos(current_a_position)
        perceptual.setImage('images/' + diff_category + '1.jpg')
        semantic.setPos(current_b_position)
        semantic.setImage('images/' + same_category + '1.jpg')
        # setup some python lists for storing info about the choice
        choice.x = []
        choice.y = []
        choice.leftButton = []
        choice.midButton = []
        choice.rightButton = []
        choice.time = []
        choice.corr = []
        choice.clicked_name = []
        gotValidClick = False  # until a click is received
        question.setColor(text_color, colorSpace='rgb')
        question.setText(sentence)
        # keep track of which components have finished
        trialComponents = [target_pic, perceptual, semantic, choice, question]
        for thisComponent in trialComponents:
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
        
        # --- Run Routine "trial" ---
        routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *target_pic* updates
            
            # if target_pic is starting this frame...
            if target_pic.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                target_pic.frameNStart = frameN  # exact frame index
                target_pic.tStart = t  # local t and not account for scr refresh
                target_pic.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(target_pic, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'target_pic.started')
                # update status
                target_pic.status = STARTED
                target_pic.setAutoDraw(True)
            
            # if target_pic is active this frame...
            if target_pic.status == STARTED:
                # update params
                pass
            
            # *perceptual* updates
            
            # if perceptual is starting this frame...
            if perceptual.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                perceptual.frameNStart = frameN  # exact frame index
                perceptual.tStart = t  # local t and not account for scr refresh
                perceptual.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(perceptual, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'perceptual.started')
                # update status
                perceptual.status = STARTED
                perceptual.setAutoDraw(True)
            
            # if perceptual is active this frame...
            if perceptual.status == STARTED:
                # update params
                pass
            
            # *semantic* updates
            
            # if semantic is starting this frame...
            if semantic.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                semantic.frameNStart = frameN  # exact frame index
                semantic.tStart = t  # local t and not account for scr refresh
                semantic.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(semantic, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'semantic.started')
                # update status
                semantic.status = STARTED
                semantic.setAutoDraw(True)
            
            # if semantic is active this frame...
            if semantic.status == STARTED:
                # update params
                pass
            # *choice* updates
            
            # if choice is starting this frame...
            if choice.status == NOT_STARTED and t >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                choice.frameNStart = frameN  # exact frame index
                choice.tStart = t  # local t and not account for scr refresh
                choice.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(choice, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.addData('choice.started', t)
                # update status
                choice.status = STARTED
                choice.mouseClock.reset()
                prevButtonState = choice.getPressed()  # if button is down already this ISN'T a new click
            if choice.status == STARTED:  # only update if started and not finished!
                buttons = choice.getPressed()
                if buttons != prevButtonState:  # button state changed?
                    prevButtonState = buttons
                    if sum(buttons) > 0:  # state changed to a new click
                        # check if the mouse was inside our 'clickable' objects
                        gotValidClick = False
                        clickableList = environmenttools.getFromNames([perceptual,semantic], namespace=locals())
                        for obj in clickableList:
                            # is this object clicked on?
                            if obj.contains(choice):
                                gotValidClick = True
                                choice.clicked_name.append(obj.name)
                        # check whether click was in correct object
                        if gotValidClick:
                            _corr = 0
                            _corrAns = environmenttools.getFromNames(correct_answer, namespace=locals())
                            for obj in _corrAns:
                                # is this object clicked on?
                                if obj.contains(choice):
                                    _corr = 1
                            choice.corr.append(_corr)
                        x, y = choice.getPos()
                        choice.x.append(x)
                        choice.y.append(y)
                        buttons = choice.getPressed()
                        choice.leftButton.append(buttons[0])
                        choice.midButton.append(buttons[1])
                        choice.rightButton.append(buttons[2])
                        choice.time.append(choice.mouseClock.getTime())
                        if gotValidClick:
                            continueRoutine = False  # end routine on response
            
            # *question* updates
            
            # if question is starting this frame...
            if question.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                question.frameNStart = frameN  # exact frame index
                question.tStart = t  # local t and not account for scr refresh
                question.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(question, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'question.started')
                # update status
                question.status = STARTED
                question.setAutoDraw(True)
            
            # if question is active this frame...
            if question.status == STARTED:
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
            for thisComponent in trialComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial" ---
        for thisComponent in trialComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        thisExp.addData('trial.stopped', globalClock.getTime(format='float'))
        # store data for rating (TrialHandler)
        rating.addData('choice.x', choice.x)
        rating.addData('choice.y', choice.y)
        rating.addData('choice.leftButton', choice.leftButton)
        rating.addData('choice.midButton', choice.midButton)
        rating.addData('choice.rightButton', choice.rightButton)
        rating.addData('choice.time', choice.time)
        rating.addData('choice.corr', choice.corr)
        rating.addData('choice.clicked_name', choice.clicked_name)
        # the Routine "trial" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
    # completed 1.0 repeats of 'rating'
    
    # get names of stimulus parameters
    if rating.trialList in ([], [None], None):
        params = []
    else:
        params = rating.trialList[0].keys()
    # save data for this loop
    rating.saveAsExcel(filename + '.xlsx', sheetName='rating',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    
    # --- Prepare to start Routine "wait" ---
    continueRoutine = True
    # update component parameters for each repeat
    thisExp.addData('wait.started', globalClock.getTime(format='float'))
    close_experiment.keys = []
    close_experiment.rt = []
    _close_experiment_allKeys = []
    # keep track of which components have finished
    waitComponents = [wait_instruction, close_instruction, close_experiment]
    for thisComponent in waitComponents:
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
    
    # --- Run Routine "wait" ---
    routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *wait_instruction* updates
        
        # if wait_instruction is starting this frame...
        if wait_instruction.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            wait_instruction.frameNStart = frameN  # exact frame index
            wait_instruction.tStart = t  # local t and not account for scr refresh
            wait_instruction.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(wait_instruction, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'wait_instruction.started')
            # update status
            wait_instruction.status = STARTED
            wait_instruction.setAutoDraw(True)
        
        # if wait_instruction is active this frame...
        if wait_instruction.status == STARTED:
            # update params
            pass
        
        # if wait_instruction is stopping this frame...
        if wait_instruction.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > wait_instruction.tStartRefresh + 4-frameTolerance:
                # keep track of stop time/frame for later
                wait_instruction.tStop = t  # not accounting for scr refresh
                wait_instruction.tStopRefresh = tThisFlipGlobal  # on global time
                wait_instruction.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'wait_instruction.stopped')
                # update status
                wait_instruction.status = FINISHED
                wait_instruction.setAutoDraw(False)
        
        # *close_instruction* updates
        
        # if close_instruction is starting this frame...
        if close_instruction.status == NOT_STARTED and tThisFlip >= 4-frameTolerance:
            # keep track of start time/frame for later
            close_instruction.frameNStart = frameN  # exact frame index
            close_instruction.tStart = t  # local t and not account for scr refresh
            close_instruction.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(close_instruction, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'close_instruction.started')
            # update status
            close_instruction.status = STARTED
            close_instruction.setAutoDraw(True)
        
        # if close_instruction is active this frame...
        if close_instruction.status == STARTED:
            # update params
            pass
        
        # *close_experiment* updates
        waitOnFlip = False
        
        # if close_experiment is starting this frame...
        if close_experiment.status == NOT_STARTED and tThisFlip >= 4-frameTolerance:
            # keep track of start time/frame for later
            close_experiment.frameNStart = frameN  # exact frame index
            close_experiment.tStart = t  # local t and not account for scr refresh
            close_experiment.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(close_experiment, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'close_experiment.started')
            # update status
            close_experiment.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(close_experiment.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(close_experiment.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if close_experiment.status == STARTED and not waitOnFlip:
            theseKeys = close_experiment.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _close_experiment_allKeys.extend(theseKeys)
            if len(_close_experiment_allKeys):
                close_experiment.keys = _close_experiment_allKeys[-1].name  # just the last key pressed
                close_experiment.rt = _close_experiment_allKeys[-1].rt
                close_experiment.duration = _close_experiment_allKeys[-1].duration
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
        for thisComponent in waitComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "wait" ---
    for thisComponent in waitComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    thisExp.addData('wait.stopped', globalClock.getTime(format='float'))
    thisExp.nextEntry()
    # the Routine "wait" was not non-slip safe, so reset the non-slip timer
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
