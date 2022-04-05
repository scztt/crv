ArrayUGens : UGen {
	*ar { |freq, phase, amp|
		^this.multiNew('audio', freq, phase, amp);
	}
	checkInputs {
		^this.checkValidInputs;
	}
}
