// SPDX-License-Identifier: MIT
pragma solidity ^0.6.10;

contract EdgeCommunication {
    mapping(address => bool)    public registered;
    mapping(address => string)  public agentIds;
    mapping(string => address)  public agentAddresses;
    mapping(address => uint256) public uploadNonce;
    mapping(bytes32 => bytes32) public dataRecords;
    mapping(bytes32 => bool)    public validationRecords;
    mapping(string => uint256)  public reportCount;
    uint256 public totalAgents;

    event DeviceRegistered(address indexed agent, string agentId, uint256 timestamp);
    event DataUploaded(address indexed agent, bytes32 dataHash, uint256 nonce, uint256 blockNumber);
    event DataValidated(address indexed validator, bytes32 dataHash, bool isValid, uint256 timestamp);
    event ByzantineReported(address indexed reporter, bytes32 evidenceHash, string suspectId, uint256 timestamp);
    event AgentQuarantined(string agentId, uint256 reportCount, uint256 timestamp);

    constructor() public { totalAgents = 0; }

    function registerDevice(string memory agentId) public returns (bool) {
        require(!registered[msg.sender], "Already registered");
        require(agentAddresses[agentId] == address(0), "ID taken");
        registered[msg.sender]   = true;
        agentIds[msg.sender]     = agentId;
        agentAddresses[agentId]  = msg.sender;
        uploadNonce[msg.sender]  = 0;
        totalAgents++;
        emit DeviceRegistered(msg.sender, agentId, block.timestamp);
        return true;
    }

    function uploadData(bytes32 dataHash, string memory metadata) public returns (bytes32) {
        require(registered[msg.sender], "Not registered");
        uint256 nonce    = uploadNonce[msg.sender];
        bytes32 key      = keccak256(abi.encodePacked(dataHash, nonce));
        dataRecords[key] = bytes32(
            (uint256(uint160(msg.sender)) << 96) |
            (uint256(uint32(block.number)) << 64) |
            uint256(uint64(nonce))
        );
        uploadNonce[msg.sender] = nonce + 1;
        emit DataUploaded(msg.sender, dataHash, nonce, block.number);
        return key;
    }

    function validateData(bytes32 dataHash, bool isValid) public returns (bool) {
        require(registered[msg.sender], "Not registered");
        validationRecords[dataHash] = isValid;
        emit DataValidated(msg.sender, dataHash, isValid, block.timestamp);
        return true;
    }

    function reportByzantine(bytes32 evidenceHash, string memory suspectId) public returns (bool) {
        require(registered[msg.sender], "Not registered");
        reportCount[suspectId]++;
        emit ByzantineReported(msg.sender, evidenceHash, suspectId, block.timestamp);
        if (reportCount[suspectId] >= 3) {
            emit AgentQuarantined(suspectId, reportCount[suspectId], block.timestamp);
        }
        return true;
    }

    function getReportCount(string memory agentId) public view returns (uint256) {
        return reportCount[agentId];
    }

    function verifyRecord(bytes32 dataHash, uint256 nonce, address claimedAgent) public view returns (bool) {
        bytes32 key    = keccak256(abi.encodePacked(dataHash, nonce));
        bytes32 record = dataRecords[key];
        if (record == bytes32(0)) return false;
        address stored = address(uint160(uint256(record) >> 96));
        return (stored == claimedAgent);
    }
}
